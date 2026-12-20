#ifndef Q35_TEMPLATE_H
#define Q35_TEMPLATE_H

// Qwen3.5 / Qwen4 chat template renderer (backend B).
//
// This is a dedicated C implementation of the `tokenizer.chat_template` stored in the
// Qwen3.5 GGUFs, plus a separate Qwen4 variant matching the Qwen4 template (reasoning
// effort preamble, compact reasoning blocks, developer role, tool-result ordering and
// per-message tool turns).  Qwen3.5/Qwen3.6 rendering is unchanged.  Byte-for-byte parity
// with llama-server --jinja is gated by G8.

#include "q35_json.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char         *role;              // owned
    char         *content;           // owned, rendered text parts concatenated
    char         *reasoning_content; // owned, may be NULL
    qj_val       *tool_calls;        // borrowed from the request tree, may be NULL
    const qj_val *content_val;       // borrowed from the request tree, may be NULL
    const qj_val *reasoning_val;     // borrowed, `reasoning_content` value if present
    const qj_val *reasoning_alt_val; // borrowed, `reasoning` value if present
    const qj_val *tool_call_id_val;  // borrowed, `tool_call_id` value if present
} q35_msg;

typedef struct {
    q35_msg *items;
    int      n;
} q35_msgs;

typedef enum {
    Q35_TEMPLATE_QWEN35 = 0,
    Q35_TEMPLATE_QWEN4  = 1,
} q35_template_variant;

typedef struct {
    int         enable_thinking;       // -1 = unset (template default), 0 = false, 1 = true
    int         add_generation_prompt; // default 1
    const char *reasoning_effort;      // borrowed string or NULL
    int         preserve_thinking;     // default 1 (Qwen4 template default)
} q35_template_opts;

// Convert the OpenAI `messages` array into the renderer's representation.  Content
// whitespace is trimmed and tool_call `arguments` strings are parsed to JSON objects,
// matching llama.cpp's server preprocessing.
int  q35_messages_from_json(const qj_val *arr, q35_msgs *out, char *err, size_t errlen);
void q35_messages_free(q35_msgs *m);

// enable_thinking default (used by /apply-template and as the server default).
int  q35_template_kwargs(const qj_val *kwargs, int *enable_thinking, int *add_generation_prompt,
                         int def_thinking, int def_add_generation_prompt);

void q35_template_opts_init(q35_template_opts *opts);
int  q35_template_opts_apply_kwargs(q35_template_opts *opts, const qj_val *kwargs,
                                    char *err, size_t errlen);
// Resolve Qwen4 template options from an OpenAI chat request body, optionally merged over
// server `--chat-template-kwargs` defaults.  Handles chat_template_kwargs, the top-level
// OpenAI `reasoning_effort` field and `add_generation_prompt`.
int  q35_qwen4_opts_from_request(const qj_val *body, const qj_val *default_kwargs,
                                 q35_template_opts *opts, char *err, size_t errlen);
// Validate the Qwen4 thinking settings and return the effective effort string.
int  q35_qwen4_resolve_effort(const q35_template_opts *opts, const char **effort,
                              char *err, size_t errlen);

// Render.  `tools` is the OpenAI tools array or NULL.  Returns a malloc'd UTF-8 string or
// NULL with a message in err.
char *q35_render_chat(const q35_msgs *m, const qj_val *tools, int add_generation_prompt,
                      int enable_thinking, char *err, size_t errlen);
char *q35_render_chat_ex(const q35_msgs *m, const qj_val *tools, const q35_template_opts *opts,
                         q35_template_variant variant, char *err, size_t errlen);

// Trim helpers (Python str.strip() semantics for ASCII whitespace).
char *q35_trim_dup(const char *s);

#ifdef __cplusplus
}
#endif

#endif
