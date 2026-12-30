// Chat conversion functions for server (OAI streaming diffs)

#pragma once

#include "chat.h"
#include "json.h"

common_json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff);
