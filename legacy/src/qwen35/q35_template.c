#include "q35_template.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

char *q35_trim_dup(const char *s) {
    if (!s) return strdup("");
    while (*s && is_ws(*s)) s++;
    size_t n = strlen(s);
    while (n > 0 && is_ws(s[n - 1])) n--;
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static int str_trim_empty(const char *s) {
    if (!s) return 1;
    while (*s && is_ws(*s)) s++;
    return *s == '\0';
}

// Concatenate a message `content` (string, array of text parts, or null).
static char *render_content(const qj_val *v) {
    if (!v || v->type == QJ_NULL) return strdup("");
    if (v->type == QJ_STR) return strdup(v->str);
    if (v->type == QJ_ARR) {
        q35_buf b;
        q35_buf_init(&b);
        for (int i = 0; i < v->n; i++) {
            const qj_val *item = v->items[i];
            if (!item) continue;
            if (item->type == QJ_STR) { q35_buf_append_str(&b, item->str); continue; }
            if (item->type != QJ_OBJ) continue;
            const qj_val *text = qj_get(item, "text");
            if (text) {
                if (text->type == QJ_STR) q35_buf_append_str(&b, text->str);
                else { q35_buf t; q35_buf_init(&t); qj_dump_string(&t, text); q35_buf_append_str(&b, t.data ? t.data : ""); q35_buf_free(&t); }
            }
        }
        return b.data ? b.data : strdup("");
    }
    return strdup("");
}

int q35_messages_from_json(const qj_val *arr, q35_msgs *out, char *err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    if (!arr || arr->type != QJ_ARR) {
        snprintf(err, errlen, "messages must be an array");
        return -1;
    }
    out->n = arr->n;
    out->items = (q35_msg *)calloc((size_t)(arr->n ? arr->n : 1), sizeof(q35_msg));
    for (int i = 0; i < arr->n; i++) {
        const qj_val *m = arr->items[i];
        if (!m || m->type != QJ_OBJ) {
            snprintf(err, errlen, "message %d is not an object", i);
            return -1;
        }
        const char *role = qj_str(qj_get(m, "role"));
        const char *r = role ? role : "";
        // llama.cpp maps the developer role to system.
        if (strcmp(r, "developer") == 0) r = "system";
        q35_msg *dst = &out->items[i];
        dst->role = strdup(r);
        char *content = render_content(qj_get(m, "content"));
        dst->content = q35_trim_dup(content);
        free(content);
        dst->content_val = qj_get(m, "content");
        const qj_val *rc = qj_get(m, "reasoning_content");
        dst->reasoning_content = (rc && rc->type == QJ_STR) ? q35_trim_dup(rc->str) : NULL;
        dst->reasoning_val = rc;
        dst->reasoning_alt_val = qj_get(m, "reasoning");
        dst->tool_call_id_val = qj_get(m, "tool_call_id");
        dst->tool_calls = qj_get(m, "tool_calls");
        // llama.cpp parses string `arguments` into JSON before rendering; invalid JSON is
        // a request error there and here.
        if (dst->tool_calls && dst->tool_calls->type == QJ_ARR) {
            for (int k = 0; k < dst->tool_calls->n; k++) {
                qj_val *tc = dst->tool_calls->items[k];
                if (!tc || tc->type != QJ_OBJ) continue;
                qj_val *fn = qj_get(tc, "function");
                if (!fn) fn = tc;
                qj_val *args = qj_get(fn, "arguments");
                if (args && args->type == QJ_STR) {
                    qj_val *parsed = qj_parse(args->str, strlen(args->str));
                    if (!parsed) {
                        snprintf(err, errlen, "tool_call arguments is not valid JSON");
                        return -1;
                    }
                    // Replace the string value in place with the parsed object.
                    free(args->str);
                    *args = *parsed;
                    free(parsed);
                }
            }
        }
    }
    return 0;
}

void q35_messages_free(q35_msgs *m) {
    if (!m || !m->items) return;
    for (int i = 0; i < m->n; i++) {
        free(m->items[i].role);
        free(m->items[i].content);
        free(m->items[i].reasoning_content);
    }
    free(m->items);
    m->items = NULL;
    m->n = 0;
}

int q35_template_kwargs(const qj_val *kwargs, int *enable_thinking, int *add_generation_prompt,
                        int def_thinking, int def_add_generation_prompt) {
    int et = def_thinking, agp = def_add_generation_prompt;
    if (kwargs && kwargs->type == QJ_OBJ) {
        const qj_val *v = qj_get(kwargs, "enable_thinking");
        if (v) et = qj_bool(v, et);
        v = qj_get(kwargs, "add_generation_prompt");
        if (v) agp = qj_bool(v, agp);
    }
    if (enable_thinking) *enable_thinking = et;
    if (add_generation_prompt) *add_generation_prompt = agp;
    return 0;
}

void q35_template_opts_init(q35_template_opts *opts) {
    if (!opts) return;
    opts->enable_thinking = -1;
    opts->add_generation_prompt = 1;
    opts->reasoning_effort = NULL;
    opts->preserve_thinking = 1;
}

int q35_template_opts_apply_kwargs(q35_template_opts *opts, const qj_val *kwargs,
                                   char *err, size_t errlen) {
    if (!opts || !kwargs || kwargs->type != QJ_OBJ) return 0;
    const qj_val *v;
    if ((v = qj_get(kwargs, "enable_thinking"))) {
        if (v->type == QJ_BOOL) opts->enable_thinking = v->boolean ? 1 : 0;
        else if (v->type == QJ_NULL) opts->enable_thinking = -1;
        else {
            snprintf(err, errlen, "invalid type for \"enable_thinking\" (expected boolean)");
            return -1;
        }
    }
    if ((v = qj_get(kwargs, "add_generation_prompt"))) {
        if (v->type == QJ_BOOL) opts->add_generation_prompt = v->boolean;
        else if (v->type != QJ_NULL) opts->add_generation_prompt = qj_bool(v, opts->add_generation_prompt);
    }
    if ((v = qj_get(kwargs, "reasoning_effort"))) {
        if (v->type == QJ_NULL) opts->reasoning_effort = NULL;
        else if (v->type == QJ_STR) opts->reasoning_effort = v->str;
        else {
            snprintf(err, errlen, "invalid type for \"reasoning_effort\" (expected string)");
            return -1;
        }
    }
    if ((v = qj_get(kwargs, "preserve_thinking"))) {
        if (v->type == QJ_BOOL) opts->preserve_thinking = v->boolean ? 1 : 0;
        else if (v->type == QJ_NULL) opts->preserve_thinking = 1;
        else {
            snprintf(err, errlen, "Unexpected preserve_thinking. Expected true, false or none.");
            return -1;
        }
    }
    return 0;
}

int q35_qwen4_resolve_effort(const q35_template_opts *opts, const char **effort,
                             char *err, size_t errlen) {
    const char *re = opts ? opts->reasoning_effort : NULL;
    if (re && strcmp(re, "xhigh") != 0 && strcmp(re, "high") != 0 &&
        strcmp(re, "low") != 0 && strcmp(re, "off") != 0) {
        snprintf(err, errlen,
                 "Unexpected reasoning effort %s. Supported efforts are xhigh, high, low and off.",
                 re);
        return -1;
    }
    int et = opts ? opts->enable_thinking : -1;
    if (et < 0) {
        *effort = re ? re : "high";
    } else if (et) {
        if (re && strcmp(re, "off") == 0) {
            snprintf(err, errlen,
                     "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
            return -1;
        }
        *effort = re ? re : "high";
    } else {
        if (re && strcmp(re, "off") != 0) {
            snprintf(err, errlen,
                     "Conflicting thinking settings: enable_thinking=false with reasoning_effort=%s.",
                     re);
            return -1;
        }
        *effort = "off";
    }
    return 0;
}

int q35_qwen4_opts_from_request(const qj_val *body, const qj_val *default_kwargs,
                                q35_template_opts *opts, char *err, size_t errlen) {
    q35_template_opts_init(opts);
    if (q35_template_opts_apply_kwargs(opts, default_kwargs, err, errlen) != 0) return -1;
    if (body) {
        if (q35_template_opts_apply_kwargs(opts, qj_get(body, "chat_template_kwargs"),
                                           err, errlen) != 0)
            return -1;
        const qj_val *ag = qj_get(body, "add_generation_prompt");
        if (ag) opts->add_generation_prompt = qj_bool(ag, opts->add_generation_prompt);
        const qj_val *effv = qj_get(body, "reasoning_effort");
        if (effv && effv->type != QJ_NULL) {
            const char *eff = qj_str(effv);
            if (!eff) {
                snprintf(err, errlen, "reasoning_effort must be a string");
                return -1;
            }
            if (strcmp(eff, "none") == 0 || strcmp(eff, "off") == 0) {
                opts->enable_thinking = 0;
                opts->reasoning_effort = NULL;
            } else if (eff[0]) {
                if (strcmp(eff, "low") != 0 && strcmp(eff, "high") != 0 &&
                    strcmp(eff, "xhigh") != 0) {
                    snprintf(err, errlen,
                             "reasoning_effort \"%s\" is not supported by the chat template, "
                             "supported levels: low, high, xhigh", eff);
                    return -1;
                }
                opts->reasoning_effort = eff;
            }
        }
    }
    const char *effort = NULL;
    return q35_qwen4_resolve_effort(opts, &effort, err, errlen);
}

// `content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')`
static char *derive_reasoning(const char *content) {
    const char *close = strstr(content, "</think>");
    if (!close) return NULL;
    size_t head = (size_t)(close - content);
    while (head > 0 && content[head - 1] == '\n') head--;
    // last '<think>' in [0, head)
    const char *open = NULL;
    const char *scan = content;
    while ((scan = strstr(scan, "<think>")) != NULL && (size_t)(scan - content) < head) {
        open = scan;
        scan += 7;
    }
    const char *start = open ? open + 7 : content;
    while (start < content + head && *start == '\n') start++;
    size_t n = (size_t)(content + head - start);
    char *out = (char *)malloc(n + 1);
    memcpy(out, start, n);
    out[n] = '\0';
    return out;
}

static void append_system_tools(q35_buf *b, const qj_val *tools) {
    q35_buf_append_str(b, "<|im_start|>system\n");
    q35_buf_append_str(b, "# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (int i = 0; i < tools->n; i++) {
        q35_buf_append_str(b, "\n");
        qj_dump(b, tools->items[i]);
    }
    q35_buf_append_str(b, "\n</tools>");
    q35_buf_append_str(b,
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
        "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
        "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
        "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...>"
        "</function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n- You may provide optional reasoning for your "
        "function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your "
        "current knowledge and do not tell the user about function calls\n</IMPORTANT>");
}

static char *render_qwen35_chat(const q35_msgs *m, const qj_val *tools, int add_generation_prompt,
                                int enable_thinking, char *err, size_t errlen) {
    if (!m || m->n <= 0) {
        snprintf(err, errlen, "messages must not be empty");
        return NULL;
    }
    const int has_tools = tools && tools->type == QJ_ARR && tools->n > 0;
    q35_buf b;
    q35_buf_init(&b);

    const int first_system = strcmp(m->items[0].role, "system") == 0;
    if (has_tools) {
        append_system_tools(&b, tools);
        if (first_system) {
            char *c = q35_trim_dup(m->items[0].content);
            if (c && c[0]) {
                q35_buf_append_str(&b, "\n\n");
                q35_buf_append_str(&b, c);
            }
            free(c);
        }
        q35_buf_append_str(&b, "<|im_end|>\n");
    } else if (first_system) {
        char *c = q35_trim_dup(m->items[0].content);
        q35_buf_append_str(&b, "<|im_start|>system\n");
        q35_buf_append_str(&b, c ? c : "");
        q35_buf_append_str(&b, "<|im_end|>\n");
        free(c);
    }

    // last_query_index: last user message that is not a tool response.
    int last_query = -1;
    for (int i = m->n - 1; i >= 0; i--) {
        if (strcmp(m->items[i].role, "user") != 0) continue;
        const char *c = m->items[i].content ? m->items[i].content : "";
        size_t L = strlen(c);
        int starts = strncmp(c, "<tool_response>", 15) == 0;
        int ends = L >= 16 && strcmp(c + L - 16, "</tool_response>") == 0;
        if (!(starts && ends)) { last_query = i; break; }
    }
    if (last_query < 0) {
        snprintf(err, errlen, "No user query found in messages");
        q35_buf_free(&b);
        return NULL;
    }

    for (int i = 0; i < m->n; i++) {
        const q35_msg *msg = &m->items[i];
        const char *role = msg->role;
        const char *content = msg->content ? msg->content : "";
        char *trimmed = q35_trim_dup(content);
        if (strcmp(role, "system") == 0) {
            if (i != 0) {
                snprintf(err, errlen, "System message must be at the beginning");
                free(trimmed);
                q35_buf_free(&b);
                return NULL;
            }
            // Emitted above.
        } else if (strcmp(role, "user") == 0) {
            q35_buf_append_str(&b, "<|im_start|>user\n");
            q35_buf_append_str(&b, trimmed);
            q35_buf_append_str(&b, "<|im_end|>\n");
        } else if (strcmp(role, "assistant") == 0) {
            char *reasoning = msg->reasoning_content ? q35_trim_dup(msg->reasoning_content)
                                                     : derive_reasoning(trimmed);
            char *body = trimmed;
            if (!msg->reasoning_content && reasoning) {
                const char *close = strstr(trimmed, "</think>");
                const char *after = close + 8;
                while (*after == '\n') after++;
                body = strdup(after);
            }
            q35_buf_append_str(&b, "<|im_start|>assistant\n");
            if (i > last_query) {
                q35_buf_append_str(&b, "<think>\n");
                q35_buf_append_str(&b, reasoning ? reasoning : "");
                q35_buf_append_str(&b, "\n</think>\n\n");
                q35_buf_append_str(&b, body);
            } else {
                q35_buf_append_str(&b, body);
            }
            free(reasoning);
            if (body != trimmed) free(body);
            if (msg->tool_calls && msg->tool_calls->type == QJ_ARR && msg->tool_calls->n > 0) {
                int first_call = 1;
                for (int k = 0; k < msg->tool_calls->n; k++) {
                    const qj_val *tc = msg->tool_calls->items[k];
                    if (!tc || tc->type != QJ_OBJ) continue;
                    const qj_val *fn = qj_get(tc, "function");
                    if (!fn) fn = tc;
                    const char *name = qj_str(qj_get(fn, "name"));
                    if (!name) name = "";
                    if (first_call) {
                        char *ct = q35_trim_dup(content);
                        if (ct && ct[0]) q35_buf_append_str(&b, "\n\n<tool_call>\n<function=");
                        else q35_buf_append_str(&b, "<tool_call>\n<function=");
                        free(ct);
                        first_call = 0;
                    } else {
                        q35_buf_append_str(&b, "\n<tool_call>\n<function=");
                    }
                    q35_buf_append_str(&b, name);
                    q35_buf_append_str(&b, ">\n");
                    const qj_val *args = qj_get(fn, "arguments");
                    if (args && args->type == QJ_OBJ) {
                        for (int a = 0; a < args->n; a++) {
                            const qj_val *av = args->items[a];
                            q35_buf_append_str(&b, "<parameter=");
                            q35_buf_append_str(&b, args->keys[a]);
                            q35_buf_append_str(&b, ">\n");
                            if (av->type == QJ_OBJ || av->type == QJ_ARR) qj_dump(&b, av);
                            else qj_dump_string(&b, av);
                            q35_buf_append_str(&b, "\n</parameter>\n");
                        }
                    }
                    q35_buf_append_str(&b, "</function>\n</tool_call>");
                }
            }
            q35_buf_append_str(&b, "<|im_end|>\n");
        } else if (strcmp(role, "tool") == 0) {
            const q35_msg *prev = i > 0 ? &m->items[i - 1] : NULL;
            const q35_msg *next = (i + 1 < m->n) ? &m->items[i + 1] : NULL;
            if (prev && strcmp(prev->role, "tool") != 0) q35_buf_append_str(&b, "<|im_start|>user");
            q35_buf_append_str(&b, "\n<tool_response>\n");
            q35_buf_append_str(&b, trimmed);
            q35_buf_append_str(&b, "\n</tool_response>");
            if ((next && strcmp(next->role, "tool") != 0) || !next)
                q35_buf_append_str(&b, "<|im_end|>\n");
        } else {
            snprintf(err, errlen, "Unexpected message role: %s", role);
            free(trimmed);
            q35_buf_free(&b);
            return NULL;
        }
        free(trimmed);
    }

    if (add_generation_prompt) {
        q35_buf_append_str(&b, "<|im_start|>assistant\n");
        if (enable_thinking) q35_buf_append_str(&b, "<think>\n");
        else q35_buf_append_str(&b, "<think>\n\n</think>\n\n");
    }
    return b.data ? b.data : strdup("");
}

// ---------------------------------------------------------------------------
// Qwen4 template (exact semantics of models/unsloth/Qwen4-35B-A3B GGUF
// tokenizer.chat_template)
// ---------------------------------------------------------------------------

static int q4_truthy(const qj_val *v) {
    if (!v) return 0;
    switch (v->type) {
    case QJ_NULL: return 0;
    case QJ_BOOL: return v->boolean != 0;
    case QJ_NUM: return v->num != 0.0;
    case QJ_STR: return v->str && v->str[0] != '\0';
    case QJ_ARR:
    case QJ_OBJ: return v->n > 0;
    }
    return 0;
}

static void q4_append_text_part(q35_buf *b, const qj_val *item) {
    const qj_val *text = qj_get(item, "text");
    if (!text || text->type == QJ_NULL) return;
    if (text->type == QJ_STR) {
        q35_buf_append_str(b, text->str);
        return;
    }
    // Jinja default('', true): falsy values become the empty string.
    if ((text->type == QJ_BOOL && !text->boolean) ||
        (text->type == QJ_NUM && text->num == 0.0) ||
        ((text->type == QJ_ARR || text->type == QJ_OBJ) && text->n == 0))
        return;
    qj_dump_string(b, text);
}

static int q4_render_content(q35_buf *b, const qj_val *v, char *err, size_t errlen) {
    if (!v || v->type == QJ_NULL) return 0;
    if (v->type == QJ_STR) {
        q35_buf_append_str(b, v->str ? v->str : "");
        return 0;
    }
    if (v->type == QJ_ARR) {
        for (int i = 0; i < v->n; i++) {
            const qj_val *item = v->items[i];
            if (!item) continue;
            if (item->type == QJ_STR) {
                q35_buf_append_str(b, item->str ? item->str : "");
                continue;
            }
            const char *type = NULL;
            if (item->type == QJ_OBJ) {
                const qj_val *tv = qj_get(item, "type");
                if (tv && tv->type == QJ_STR) type = tv->str;
            }
            if (type && strcmp(type, "text") == 0) {
                q4_append_text_part(b, item);
            } else if (type && (strcmp(type, "image") == 0 || strcmp(type, "image_url") == 0)) {
                q35_buf_append_str(b, "<|vision_start|><|image_pad|><|vision_end|>");
            } else if (type && (strcmp(type, "video") == 0 || strcmp(type, "video_url") == 0)) {
                q35_buf_append_str(b, "<|vision_start|><|video_pad|><|vision_end|>");
            } else if (type && (strcmp(type, "audio") == 0 || strcmp(type, "audio_url") == 0)) {
                q35_buf_append_str(b, "<|audio_start|><|audio_pad|><|audio_end|>");
            } else {
                snprintf(err, errlen,
                         "Unexpected content part type %s. Supported types are text, image, "
                         "image_url, video, video_url, audio and audio_url.",
                         type ? type : "None");
                return -1;
            }
        }
        return 0;
    }
    qj_dump(b, v);
    return 0;
}

static int q4_render_reasoning(q35_buf *b, const qj_val *v, char *err, size_t errlen) {
    (void)err; (void)errlen;
    if (!v || v->type == QJ_NULL) return 0;
    if (v->type == QJ_STR) {
        q35_buf_append_str(b, v->str ? v->str : "");
        return 0;
    }
    if (v->type == QJ_ARR) {
        for (int i = 0; i < v->n; i++) {
            const qj_val *item = v->items[i];
            if (!item) continue;
            if (item->type == QJ_STR) {
                q35_buf_append_str(b, item->str ? item->str : "");
                continue;
            }
            int is_text = 0;
            if (item->type == QJ_OBJ) {
                const qj_val *tv = qj_get(item, "type");
                if (!tv || tv->type == QJ_NULL ||
                    (tv->type == QJ_STR && strcmp(tv->str, "text") == 0))
                    is_text = 1;
            }
            if (is_text) q4_append_text_part(b, item);
            else qj_dump(b, item);
        }
        return 0;
    }
    qj_dump(b, v);
    return 0;
}

static int q4_render_tools(q35_buf *b, const qj_val *tools, char *err, size_t errlen) {
    q35_buf_append_str(b,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (int i = 0; i < tools->n; i++) {
        const qj_val *tool = tools->items[i];
        if (!tool || tool->type != QJ_OBJ) {
            snprintf(err, errlen, "Unexpected tool spec. Expected a function schema dict.");
            return -1;
        }
        const qj_val *fn = qj_get(tool, "function");
        const qj_val *tv = qj_get(tool, "type");
        const int is_fn = tv && tv->type == QJ_STR && strcmp(tv->str, "function") == 0;
        if (is_fn && fn) {
            qj_dump(b, tool);
        } else if (fn) {
            q35_buf_append_str(b, "{\"type\": \"function\", \"function\": ");
            qj_dump(b, fn);
            q35_buf_append_str(b, "}");
        } else {
            q35_buf_append_str(b, "{\"type\": \"function\", \"function\": ");
            qj_dump(b, tool);
            q35_buf_append_str(b, "}");
        }
        q35_buf_append_str(b, "\n");
    }
    q35_buf_append_str(b,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    return 0;
}

static int q4_render_tool_calls(q35_buf *b, const qj_val *tcs, char *err, size_t errlen) {
    if (!tcs || tcs->type != QJ_ARR) return 0;
    for (int i = 0; i < tcs->n; i++) {
        const qj_val *tc = tcs->items[i];
        if (!tc || tc->type != QJ_OBJ) continue;
        const qj_val *fn = qj_get(tc, "function");
        const qj_val *nv = NULL;
        const qj_val *args = NULL;
        if (fn && fn->type == QJ_OBJ) {
            nv = qj_get(fn, "name");
            args = qj_get(fn, "arguments");
        } else {
            nv = qj_get(tc, "name");
            args = qj_get(tc, "arguments");
        }
        q35_buf_append_str(b, "<tool_call>\n<function=");
        if (nv && nv->type == QJ_STR) q35_buf_append_str(b, nv->str ? nv->str : "");
        else if (nv) qj_dump_string(b, nv);
        q35_buf_append_str(b, ">\n");
        if (args && args->type == QJ_OBJ) {
            for (int a = 0; a < args->n; a++) {
                q35_buf_append_str(b, "<parameter=");
                q35_buf_append_str(b, args->keys[a]);
                q35_buf_append_str(b, ">\n");
                const qj_val *av = args->items[a];
                if (av && av->type == QJ_STR) q35_buf_append_str(b, av->str ? av->str : "");
                else qj_dump(b, av);
                q35_buf_append_str(b, "\n</parameter>\n");
            }
        } else if (args && args->type != QJ_NULL &&
                   !(args->type == QJ_STR && str_trim_empty(args->str))) {
            snprintf(err, errlen, "Unexpected argument types. Expected dict.");
            return -1;
        }
        q35_buf_append_str(b, "</function>\n</tool_call>");
    }
    return 0;
}

typedef struct {
    int msg_index;
    int pos;
} q4_pending;

typedef struct {
    char **ids;
    int    n;
    int    cap;
} q4_ids;

static void q4_ids_clear(q4_ids *ids) {
    for (int i = 0; i < ids->n; i++) free(ids->ids[i]);
    ids->n = 0;
}

static void q4_ids_free(q4_ids *ids) {
    q4_ids_clear(ids);
    free(ids->ids);
    ids->ids = NULL;
    ids->cap = 0;
}

static char *q4_stringify(const qj_val *v) {
    if (!v) return strdup("");
    if (v->type == QJ_STR) return strdup(v->str ? v->str : "");
    q35_buf b;
    q35_buf_init(&b);
    qj_dump_string(&b, v);
    return b.data ? b.data : strdup("");
}

static void q4_ids_push(q4_ids *ids, const char *s) {
    if (ids->n >= ids->cap) {
        ids->cap = ids->cap ? ids->cap * 2 : 8;
        ids->ids = (char **)realloc(ids->ids, sizeof(char *) * (size_t)ids->cap);
    }
    ids->ids[ids->n++] = strdup(s ? s : "");
}

static void q4_pending_sort(q4_pending *p, int n) {
    // Stable insertion sort by `position` (ascending).
    for (int i = 1; i < n; i++) {
        q4_pending cur = p[i];
        int j = i - 1;
        while (j >= 0 && p[j].pos > cur.pos) {
            p[j + 1] = p[j];
            j--;
        }
        p[j + 1] = cur;
    }
}

static int q4_build_order(const q35_msgs *m, int *ordered, q4_ids *call_ids,
                          char *err, size_t errlen) {
    int n_ordered = 0;
    q4_pending *pending = (q4_pending *)malloc(sizeof(q4_pending) * (size_t)m->n);
    if (!pending) { snprintf(err, errlen, "out of memory"); return -1; }
    int n_pending = 0;
    int unresolved = 0;
    for (int i = 0; i <= m->n; i++) {
        const q35_msg *msg = i < m->n ? &m->items[i] : NULL;
        const char *role = msg && msg->role ? msg->role : "";
        if (!msg || strcmp(role, "tool") != 0) {
            if (!unresolved) q4_pending_sort(pending, n_pending);
            for (int k = 0; k < n_pending; k++) ordered[n_ordered++] = pending[k].msg_index;
            n_pending = 0;
            unresolved = 0;
            if (msg) {
                if (strcmp(role, "assistant") == 0) {
                    q4_ids_clear(call_ids);
                    const qj_val *tcs = msg->tool_calls;
                    if (tcs && tcs->type == QJ_ARR) {
                        for (int c = 0; c < tcs->n; c++) {
                            const qj_val *call = tcs->items[c];
                            if (!call || call->type != QJ_OBJ) continue;
                            const qj_val *idv = qj_get(call, "id");
                            if (!idv || idv->type == QJ_NULL) continue;
                            char *s = q4_stringify(idv);
                            q4_ids_push(call_ids, s);
                            free(s);
                        }
                    }
                }
                ordered[n_ordered++] = i;
            }
            continue;
        }
        // Tool result: media/typed content or unresolved tool_call_id disables reordering.
        const qj_val *cv = msg->content_val;
        if (cv && cv->type != QJ_STR && cv->type != QJ_NULL) {
            if (cv->type == QJ_ARR) {
                for (int p = 0; p < cv->n; p++) {
                    const qj_val *part = cv->items[p];
                    if (!part) continue;
                    if (part->type == QJ_STR) continue;
                    if (part->type != QJ_OBJ) { unresolved = 1; break; }
                    const qj_val *tv = qj_get(part, "type");
                    if (!tv || tv->type != QJ_STR || strcmp(tv->str, "text") != 0) {
                        unresolved = 1;
                        break;
                    }
                }
            } else {
                unresolved = 1;
            }
        }
        int pos = -1;
        const qj_val *cidv = msg->tool_call_id_val;
        if (cidv && cidv->type != QJ_NULL) {
            char *cid = q4_stringify(cidv);
            for (int k = 0; k < call_ids->n; k++) {
                if (strcmp(call_ids->ids[k], cid) == 0) { pos = k; break; }
            }
            free(cid);
        }
        if (pos < 0) unresolved = 1;
        pending[n_pending++] = (q4_pending){ i, pos };
    }
    free(pending);
    return 0;
}

static int q4_append_trimmed(q35_buf *b, const qj_val *v, int reasoning,
                             char *err, size_t errlen) {
    q35_buf tmp;
    q35_buf_init(&tmp);
    int rc = reasoning ? q4_render_reasoning(&tmp, v, err, errlen)
                       : q4_render_content(&tmp, v, err, errlen);
    if (rc != 0) { q35_buf_free(&tmp); return -1; }
    char *s = q35_trim_dup(tmp.data ? tmp.data : "");
    if (s) { q35_buf_append_str(b, s); free(s); }
    q35_buf_free(&tmp);
    return 0;
}

static char *render_qwen4_chat(const q35_msgs *m, const qj_val *tools,
                               const q35_template_opts *opts_in, char *err, size_t errlen) {
    if (!m || m->n <= 0) {
        snprintf(err, errlen, "messages must not be empty");
        return NULL;
    }
    q35_template_opts opts_def;
    if (!opts_in) {
        q35_template_opts_init(&opts_def);
        opts_in = &opts_def;
    }
    const char *effort = NULL;
    if (q35_qwen4_resolve_effort(opts_in, &effort, err, errlen) != 0) return NULL;

    int *ordered = (int *)malloc(sizeof(int) * (size_t)m->n);
    if (!ordered) { snprintf(err, errlen, "out of memory"); return NULL; }
    q4_ids call_ids;
    memset(&call_ids, 0, sizeof(call_ids));
    if (q4_build_order(m, ordered, &call_ids, err, errlen) != 0) {
        q4_ids_free(&call_ids);
        free(ordered);
        return NULL;
    }
    q4_ids_free(&call_ids);

    int last_user = -1;
    if (!opts_in->preserve_thinking) {
        for (int i = 0; i < m->n; i++) {
            const char *role = m->items[ordered[i]].role;
            if (role && strcmp(role, "user") == 0) last_user = i;
        }
    }

    q35_buf b;
    q35_buf_init(&b);
    q35_buf_append_str(&b, "<|im_start|>system\nReasoning effort is set to ");
    q35_buf_append_str(&b, effort);
    q35_buf_append_str(&b, ".");
    const int has_tools = tools && q4_truthy(tools);
    if (has_tools) {
        q35_buf_append_str(&b, "\n\n");
        if (tools->type != QJ_ARR || q4_render_tools(&b, tools, err, errlen) != 0) {
            if (tools->type != QJ_ARR)
                snprintf(err, errlen, "Unexpected tool spec. Expected an array.");
            free(ordered);
            q35_buf_free(&b);
            return NULL;
        }
    }
    q35_buf_append_str(&b, "<|im_end|>\n");

    for (int oi = 0; oi < m->n; oi++) {
        const q35_msg *msg = &m->items[ordered[oi]];
        const char *role = msg->role ? msg->role : "";
        if (strcmp(role, "developer") == 0) role = "system";
        if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            q35_buf_append_str(&b, "<|im_start|>");
            q35_buf_append_str(&b, role);
            q35_buf_append_str(&b, "\n");
            if (q4_render_content(&b, msg->content_val, err, errlen) != 0) goto fail;
            q35_buf_append_str(&b, "<|im_end|>\n");
        } else if (strcmp(role, "assistant") == 0) {
            q35_buf_append_str(&b, "<|im_start|>assistant\n<think>");
            if (!opts_in->preserve_thinking && oi < last_user) {
                // old-turn reasoning dropped
            } else if (msg->reasoning_val) {
                if (q4_append_trimmed(&b, msg->reasoning_val, 1, err, errlen) != 0) goto fail;
            } else if (msg->reasoning_alt_val) {
                if (q4_append_trimmed(&b, msg->reasoning_alt_val, 1, err, errlen) != 0) goto fail;
            }
            q35_buf_append_str(&b, "</think>");
            if (q4_append_trimmed(&b, msg->content_val, 0, err, errlen) != 0) goto fail;
            if (q4_truthy(msg->tool_calls)) {
                if (q4_render_tool_calls(&b, msg->tool_calls, err, errlen) != 0) goto fail;
            }
            q35_buf_append_str(&b, "<|im_end|>\n");
        } else if (strcmp(role, "tool") == 0) {
            q35_buf_append_str(&b, "<|im_start|>tool\n");
            if (q4_render_content(&b, msg->content_val, err, errlen) != 0) goto fail;
            q35_buf_append_str(&b, "\n<|im_end|>\n");
        } else {
            snprintf(err, errlen,
                     "Unexpected message role %s. Supported roles are system, developer, "
                     "user, assistant and tool.", msg->role ? msg->role : "");
            goto fail;
        }
    }
    if (opts_in->add_generation_prompt) {
        q35_buf_append_str(&b, "<|im_start|>assistant\n<think>");
        if (strcmp(effort, "off") == 0) q35_buf_append_str(&b, "</think>");
    }
    free(ordered);
    return b.data ? b.data : strdup("");

fail:
    free(ordered);
    q35_buf_free(&b);
    return NULL;
}

char *q35_render_chat_ex(const q35_msgs *m, const qj_val *tools, const q35_template_opts *opts,
                         q35_template_variant variant, char *err, size_t errlen) {
    if (variant == Q35_TEMPLATE_QWEN4)
        return render_qwen4_chat(m, tools, opts, err, errlen);
    int add_gen = opts ? opts->add_generation_prompt : 1;
    int thinking = (opts && opts->enable_thinking == 1) ? 1 : 0;
    return render_qwen35_chat(m, tools, add_gen, thinking, err, errlen);
}

char *q35_render_chat(const q35_msgs *m, const qj_val *tools, int add_generation_prompt,
                      int enable_thinking, char *err, size_t errlen) {
    q35_template_opts opts;
    q35_template_opts_init(&opts);
    opts.add_generation_prompt = add_generation_prompt ? 1 : 0;
    opts.enable_thinking = enable_thinking ? 1 : 0;
    return q35_render_chat_ex(m, tools, &opts, Q35_TEMPLATE_QWEN35, err, errlen);
}
