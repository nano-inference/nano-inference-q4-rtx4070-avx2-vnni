#include "common.h"
#include "server-http.h"
#include "server-common.h"

#include <cpp-httplib/httplib.h>
#include <netinet/tcp.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <mutex>

//
// HTTP implementation using cpp-httplib
//

class server_http_context::Impl {
public:
    std::vector<std::unique_ptr<httplib::Server>> servers;
    std::vector<std::string> hosts;
    std::vector<std::thread> threads; // one thread per listener
    std::unique_ptr<httplib::ThreadPool> pool; // single pool shared among all listeners
    int n_threads_http = 0;
};

class server_http_task_queue : public httplib::TaskQueue {
    httplib::ThreadPool & pool;
public:
    explicit server_http_task_queue(httplib::ThreadPool & pool) : pool(pool) {}
    bool enqueue(std::function<void()> fn) override { return pool.enqueue(std::move(fn)); }
    // note: must call join() to drain the pool
    void shutdown() override { /* no-op */ }
};

server_http_context::server_http_context()
    : pimpl(std::make_unique<Impl>())
{}

server_http_context::~server_http_context() {
    // just in case any exit paths that forget to call join()
    try {
        stop();
        join();
    } catch (const std::exception & e) {
        SRV_ERR("failed to stop HTTP server: %s\n", e.what());
    } catch (...) {
        SRV_ERR("%s", "failed to stop HTTP server\n");
    }
}

static std::string ascii_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// true if the text is a dotted IPv4 address in 127.0.0.0/8
static bool ipv4_is_loopback(const std::string & s) {
    unsigned a, b, c, d;
    char tail;
    return std::sscanf(s.c_str(), "%u.%u.%u.%u%c", &a, &b, &c, &d, &tail) == 4 && a == 127 && b < 256 && c < 256 && d < 256;
}

// true if the address is loopback: 127.0.0.0/8, ::1 or an IPv4 mapped 127.0.0.0/8
static bool addr_is_loopback(const std::string & addr) {
    static const std::string mapped = "::ffff:";
    if (addr.compare(0, mapped.size(), mapped) == 0) {
        return ipv4_is_loopback(addr.substr(mapped.size()));
    }
    return addr == "::1" || ipv4_is_loopback(addr);
}

// the name of a Host header value, lowercase, without port and IPv6 brackets
static std::string host_name(const std::string & host) {
    if (!host.empty() && host[0] == '[') {
        const size_t end = host.find(']');
        return end == std::string::npos ? "" : ascii_lower(host.substr(1, end - 1));
    }
    return ascii_lower(host.substr(0, host.find(':')));
}

// DNS rebinding guard: a page whose own name resolves to 127.0.0.1 reaches a loopback
// connection with that name in Host, so Host names loopback or the host of an allowed origin
static bool request_host_is_allowed(const std::string & cors_origins, const httplib::Request & req) {
    if (!addr_is_loopback(req.local_addr)) {
        return true;
    }
    const std::string host = req.get_header_value("Host");
    const std::string name = host_name(host);
    // the unspecified addresses only reach this machine, e.g. curl http://0.0.0.0:8080
    if (name == "localhost" || name == "0.0.0.0" || name == "::" || addr_is_loopback(name)) {
        return true;
    }
    if (cors_origins == "localhost") {
        return false;
    }
    for (const auto & entry : string_split<std::string>(cors_origins, ',')) {
        const std::string allowed = string_strip(entry);
        const size_t sep = allowed.find("://");
        if (sep != std::string::npos && ascii_lower(allowed.substr(sep + 3)) == ascii_lower(host)) {
            return true;
        }
    }
    return false;
}

// CSRF guard when CORS is not "*"
// no ACAO header only hides the response, browsers still send simple requests (text/plain POST, no-cors GET), so reject them here
static bool request_origin_is_allowed(const std::string & cors_origins, const httplib::Request & req, bool is_frontend_path) {
    if (cors_origins == "*") {
        return true;
    }

    if (!request_host_is_allowed(cors_origins, req)) {
        return false;
    }

    const std::string origin = req.get_header_value("Origin");
    if (!origin.empty()) {
        // same-origin, e.g. UI opened via LAN address
        const std::string host = req.get_header_value("Host");
        const size_t sep = origin.find("://");
        if (!host.empty() && sep != std::string::npos && ascii_lower(origin.substr(sep + 3)) == ascii_lower(host)) {
            return true;
        }
        if (cors_origins == "localhost") {
            return false; // same-origin only, other localhost ports can be untrusted apps
        }
        for (const auto & allowed : string_split<std::string>(cors_origins, ',')) {
            if (string_strip(allowed) == origin) {
                return true;
            }
        }
        return false;
    }

    // no Origin: non-browser client or browser no-cors GET; if cross-site, only allow navigation to the UI
    const std::string site = req.get_header_value("Sec-Fetch-Site");
    if (site == "cross-site" || site == "same-site") {
        return req.method == "GET" && req.get_header_value("Sec-Fetch-Mode") == "navigate" && is_frontend_path;
    }
    return true;
}

bool server_http_context::init(const common_params & params) {
    port = params.port;

    pimpl->hosts = params.hostnames.empty() ? std::vector<std::string>{"127.0.0.1"} : std::vector<std::string>{params.hostnames.front()};
    pimpl->servers.emplace_back();
    if (!init_listener(params)) {
        return false;
    }

    pimpl->n_threads_http = params.n_threads_http;
    if (pimpl->n_threads_http < 1) {
        pimpl->n_threads_http = std::max(params.n_parallel + 4, static_cast<int32_t>(std::thread::hardware_concurrency() - 1));
    }
    SRV_TRC("using %d threads for HTTP server\n", pimpl->n_threads_http);
    return true;
}

bool server_http_context::init_listener(const common_params & params) {
    auto & srv = pimpl->servers.back();
    srv = std::make_unique<httplib::Server>();

    srv->set_default_headers({{"Server", "nano-inference"}});
    // srv->set_logger(log_server_request); // TODO @ngxson : this is too spamy, no very useful; improve it in the future
    srv->set_exception_handler([](const httplib::Request &, httplib::Response & res, const std::exception_ptr & ep) {
        // this is fail-safe; exceptions should already handled by `ex_wrapper`

        std::string message;
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "Unknown Exception";
        }

        res.status = 500;
        res.set_content(message, "text/plain");
        SRV_ERR("got exception: %s\n", message.c_str());
    });

    srv->set_error_handler([](const httplib::Request &, httplib::Response & res) {
        if (res.status == 404) {
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "File Not Found"},
                        {"type", "not_found_error"},
                        {"code", 404}
                    }}
                }),
                "application/json; charset=utf-8"
            );
        }
        // for other error codes, we skip processing here because it's already done by res->error()
    });

    // set timeouts and change hostname and port
    srv->set_read_timeout (params.timeout_read);
    srv->set_write_timeout(params.timeout_write);
    srv->set_socket_options([reuse_port = params.reuse_port](const socket_t sock) {
        httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
#ifdef TCP_NODELAY
        httplib::set_socket_opt(sock, IPPROTO_TCP, TCP_NODELAY, 1);
#endif
        if (reuse_port) {
#ifdef SO_REUSEPORT
            httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEPORT, 1);
#else
            SRV_WRN("%s", "SO_REUSEPORT is not supported\n");
#endif
        }
    });

    if (params.api_keys.size() == 1) {
        const auto key = params.api_keys[0];
        const std::string substr = key.substr(std::max(static_cast<int>(key.length() - 4), 0));
        SRV_TRC("api_keys: ****%s\n", substr.c_str());
    } else if (params.api_keys.size() > 1) {
        SRV_TRC("api_keys: %zu keys loaded\n", params.api_keys.size());
    }

    //
    // Middlewares
    //

    static const std::unordered_set<std::string> get_public_endpoints = {
        "/health",
    };

    auto middleware_validate_api_key = [api_keys = params.api_keys](const httplib::Request & req, httplib::Response & res) {
        // If API key is not set, skip validation
        if (api_keys.empty()) {
            return true;
        }

        // If path is public, skip validation
        if (get_public_endpoints.count(req.path)) {
            return true;
        }

        // Check for API key in the Authorization header
        std::string req_api_key = req.get_header_value("Authorization");

        // remove the "Bearer " prefix if needed
        static std::string prefix = "Bearer ";
        if (req_api_key.substr(0, prefix.size()) == prefix) {
            req_api_key = req_api_key.substr(prefix.size());
        }

        // validate the API key
        if (std::find(api_keys.begin(), api_keys.end(), req_api_key) != api_keys.end()) {
            return true; // API key is valid
        }

        // API key is invalid or not provided
        res.status = 401;
        res.set_content(
            safe_json_to_str(json {
                {"error", {
                    {"message", "Invalid API Key"},
                    {"type", "authentication_error"},
                    {"code", 401}
                }}
            }),
            "application/json; charset=utf-8"
        );

        SRV_WRN("%s", "unauthorized: Invalid API Key\n");

        return false;
    };

    auto middleware_server_state = [this](const httplib::Request &, httplib::Response & res) {
        if (!is_ready.load()) {
            // no endpoints are allowed to be accessed when the server is not ready
            // this is to prevent any data races or inconsistent states
            res.status = 503;
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "Loading model"},
                        {"type", "unavailable_error"},
                        {"code", 503}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return false;
        }
        return true;
    };

    // register server middlewares
    srv->set_pre_routing_handler([&params, middleware_validate_api_key, middleware_server_state](const httplib::Request & req, httplib::Response & res) {
        if (params.cors_origins == "*") {
            // any origin: with credentials the header can't be "*", so the request's own origin is echoed back
            res.set_header("Access-Control-Allow-Origin", params.cors_credentials ? req.get_header_value("Origin") : "*");
        } else if (params.cors_origins == "localhost") {
            // special case: same-origin only, no CORS header needed
        } else {
            // a list of origins: the header takes one origin, never the list, so the request's
            // own origin is echoed back when it is one of them, and left out otherwise
            const std::string origin = req.get_header_value("Origin");
            for (const auto & allowed : string_split<std::string>(params.cors_origins, ',')) {
                if (!origin.empty() && string_strip(allowed) == origin) {
                    res.set_header("Access-Control-Allow-Origin", origin);
                    res.set_header("Vary", "Origin");
                    break;
                }
            }
        }
        // If this is OPTIONS request, skip validation because browsers don't include Authorization header
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Credentials", params.cors_credentials ? "true" : "false");
            res.set_header("Access-Control-Allow-Methods",     params.cors_methods);
            res.set_header("Access-Control-Allow-Headers",     params.cors_headers);
            res.set_content("", "text/html"); // blank response, no data
            return httplib::Server::HandlerResponse::Handled; // skip further processing
        }
        if (!request_origin_is_allowed(params.cors_origins, req, false)) {
            SRV_WRN("(CORS) rejected cross-origin request: %s %s, host = '%s', origin = '%s', sec-fetch-site = '%s'\n",
                    req.method.c_str(), req.path.c_str(), req.get_header_value("Host").c_str(),
                    req.get_header_value("Origin").c_str(), req.get_header_value("Sec-Fetch-Site").c_str());
            res.status = 403;
            res.set_content(
                safe_json_to_str(json {
                    {"error", {
                        {"message", "Cross-origin request not allowed (see --cors-origins)"},
                        {"type", "permission_error"},
                        {"code", 403}
                    }}
                }),
                "application/json; charset=utf-8"
            );
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_server_state(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!middleware_validate_api_key(req, res)) {
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    srv->new_task_queue = [this] {
        return new server_http_task_queue(*pimpl->pool);
    };

    return true;
}

bool server_http_context::start() {
    // Bind and listen

    listening_addresses.clear();
    {
        const auto & srv = pimpl->servers[0];
        const auto & host = pimpl->hosts[0];
        srv->set_tcp_nodelay(true);
        const bool was_bound = srv->bind_to_port(host, port);
        if (!was_bound) {
            SRV_ERR("couldn't bind HTTP server socket, hostname: %s, port: %d\n", host.c_str(), port);
            stop();
            listening_addresses.clear();
            return false;
        }
        std::string display_host = (host.find(':') != std::string::npos) ? ("[" + host + "]") : host;
        if (host == "127.0.0.1" || host == "::1") {
            std::vector<std::string> addrs;
            httplib::hosted_at("localhost", addrs);
            if (std::find(addrs.begin(), addrs.end(), host) != addrs.end()) {
                display_host = "localhost";
            }
        }
        listening_addresses.push_back(string_format("http://%s:%d", display_host.c_str(), port));
    }

    // n_threads_http fixed threads (always alive), plus up to 1024 dynamic threads destroyed after each request
    // ref: https://github.com/yhirose/cpp-httplib/pull/2368
    pimpl->pool = std::make_unique<httplib::ThreadPool>(pimpl->n_threads_http, pimpl->n_threads_http + 1024);
    for (size_t i = 0; i < pimpl->servers.size(); ++i) {
        const auto & srv = pimpl->servers[i];
        pimpl->threads.emplace_back([srv = srv.get(), addr = listening_addresses[i]] {
            if (!srv->listen_after_bind()) {
                SRV_ERR("listener on %s stopped unexpectedly\n", addr.c_str());
            }
        });
        srv->wait_until_ready();
        if (!srv->is_running()) {
            SRV_ERR("couldn't start HTTP listener on %s\n", listening_addresses[i].c_str());
            stop();
            join();
            listening_addresses.clear();
            return false;
        }
    }
    return true;
}

void server_http_context::stop() const {
    for (const auto & srv : pimpl->servers) {
        if (srv) {
            srv->stop();
        }
    }
}

void server_http_context::join() {
    for (auto & thread : pimpl->threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    // Queued requests still refer to their servers until the workers finish.
    if (pimpl->pool) {
        pimpl->pool->shutdown();
        pimpl->pool.reset();
    }
}

static void set_headers(httplib::Response & res, const std::map<std::string, std::string> & headers) {
    for (const auto & [key, value] : headers) {
        res.set_header(key, value);
    }
}

// percent-decode a path component (%XX). path params arrive raw from httplib, unlike query
// params, so a conv id like "conv::model" sent as "conv%3A%3Amodel" must be decoded here to
// match the value the client put in the X-Conversation-Id header
static std::string decode_path_component(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); i++) {
        if (in[i] == '%' && i + 2 < in.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int hi = hex(in[i + 1]);
            int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(char((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

static std::map<std::string, std::string> get_params(const httplib::Request & req) {
    std::map<std::string, std::string> params;
    for (const auto & [key, value] : req.params) {
        params[key] = value;
    }
    for (const auto & [key, value] : req.path_params) {
        params[key] = decode_path_component(value);
    }
    return params;
}

// using unique_ptr for request to allow safe capturing in lambdas
using server_http_req_ptr = std::unique_ptr<server_http_req>;

static void process_handler_response(server_http_req_ptr && request, server_http_res_ptr & response, httplib::Response & res) {
    if (response->is_stream()) {
        res.status = response->status;
        // Tell Nginx to not buffer any streamed response
        response->headers["X-Accel-Buffering"] = "no";
        set_headers(res, response->headers);
        const std::string content_type = response->content_type;
        // convert to shared_ptr as both chunked_content_provider() and on_complete() need to use it
        std::shared_ptr<server_http_req> q_ptr = std::move(request);
        std::shared_ptr<server_http_res> r_ptr = std::move(response);

        const auto chunked_content_provider = [response = r_ptr](size_t, httplib::DataSink & sink) -> bool {
            std::string chunk;
            const bool has_next = response->next(chunk);
            if (!chunk.empty()) {
                if (!sink.write(chunk.data(), chunk.size())) {
                    return false;
                }
                SRV_DBG("http: streamed chunk: %s\n", chunk.c_str());
            }
            if (!has_next) {
                sink.done();
                SRV_DBG("%s", "http: stream ended\n");
            }
            return true;
        };
        const auto on_complete = [request = q_ptr, response = r_ptr](bool) mutable {
            response->on_complete();
            response.reset();
            request.reset();
        };
        res.set_chunked_content_provider(content_type, chunked_content_provider, on_complete);
    } else {
        res.status = response->status;
        set_headers(res, response->headers);
        res.set_content(response->data, response->content_type);
        response->on_complete();
    }
}

void server_http_context::get(const std::string & path, const server_http_context::handler_t & handler) const {
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        server_http_req_ptr request = std::make_unique<server_http_req>(server_http_req{
            get_params(req),
            req.body,
            req.is_connection_closed
        });
        server_http_res_ptr response = handler(*request);
        process_handler_response(std::move(request), response, res);
    };
    for (const auto & srv : pimpl->servers) {
        srv->Get(path, callback);
    }
}

void server_http_context::post(const std::string & path, const server_http_context::handler_t & handler) const {
    auto callback = [handler](const httplib::Request & req, httplib::Response & res) {
        server_http_req_ptr request = std::make_unique<server_http_req>(server_http_req{
            get_params(req),
            req.body,
            req.is_connection_closed
        });
        server_http_res_ptr response = handler(*request);
        process_handler_response(std::move(request), response, res);
    };
    for (const auto & srv : pimpl->servers) {
        srv->Post(path, callback);
    }
}
