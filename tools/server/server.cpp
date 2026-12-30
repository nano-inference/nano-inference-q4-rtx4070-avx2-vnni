#include "server-context.h"
#include "server-http.h"

#include "arg.h"
#include "common.h"
#include "nano.h"
#include "log.h"

#include <clocale>
#include <exception>
#include <functional>
#include <thread>

#include <signal.h>
#include <unistd.h>

// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",              ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/models",           ex_wrapper(routes.get_models));
    ctx_http.post("/v1/chat/completions", ex_wrapper(routes.post_chat_completions));
}

// SIGINT and SIGTERM are blocked in all threads and taken by one thread, so the handler may lock mutexes
struct server_signal_thread {
    sigset_t set;
    std::thread th;

    // must run before any other thread starts, they inherit the mask
    server_signal_thread() {
        sigemptyset(&set);
        sigaddset(&set, SIGINT);
        sigaddset(&set, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &set, nullptr);
    }

    void start(std::function<void()> on_signal) {
        th = std::thread([this, on_signal = std::move(on_signal)]() {
            int sig = 0;
            sigwait(&set, &sig);
            on_signal();

            // in case it hangs, a second Ctrl+C ends the server
            sigwait(&set, &sig);
            _exit(1);
        });
        th.detach();
    }
};

static bool server_prepare_params(common_params & params) {
    if (params.model.path.empty()) {
        SRV_ERR("%s", "no model is given, use -m\n");
        return false;
    }

    const auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins\n");
    }
    return true;
}

static int server_run(common_params & params, server_signal_thread & signals) {
    server_context ctx_server;
    server_routes  routes(params, ctx_server);

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }
    server_register_routes(ctx_http, routes);

    auto clean_up = [&]() {
        SRV_INF("%s", "cleaning up before exit...\n");
        ctx_http.stop();
        ctx_server.terminate();
        ctx_http.join();
        nano_backend_free();
    };

    // /health answers while the model is downloaded and loaded
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    // unblocks start_loop(), also when the model is still loading
    signals.start([&]() { ctx_server.terminate(); });

    if (!ctx_server.load_model(params)) {
        SRV_ERR("%s", "exiting due to model loading error\n");
        clean_up();
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);

    SRV_INF("%s", "model loaded\n");
    for (const auto & address : ctx_http.listening_addresses) {
        SRV_INF("listening on %s\n", address.c_str());
    }

    ctx_server.start_loop(); // blocks until terminate()

    clean_up();

    return 0;
}

int main(int argc, char ** argv) {
    server_signal_thread signals;

    std::setlocale(LC_NUMERIC, "C");
    signal(SIGPIPE, SIG_IGN); // ffmpeg may exit while we write to its stdin

    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, NANO_EXAMPLE_SERVER)) {
        return 1;
    }

    nano_backend_init();
    nano_numa_init(params.numa);

    common_params_print_info(params, true);

    const int result = server_prepare_params(params) ? server_run(params, signals) : 1;
    common_log_flush(common_log_main());
    return result;
}
