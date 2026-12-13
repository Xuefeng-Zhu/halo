#define _GNU_SOURCE
/* When2Call official-style MCQ log-prob scorer, llama.cpp C API, CPU.
 *
 *   w2c_mcq_score -m model.gguf -i prompts.bin -o scores.jsonl --threads 8 --ctx 8192
 *
 * Input is the length-prefixed binary from prepare_mcq.py.
 * For each item, scores the 4 official continuations (target_delimiter "") by
 * summing log P(choice tokens | prompt), with KV prefix reuse across choices.
 * --heartbeat PATH is rewritten at the start of each decode so a wrapper can
 * skip a hung item and --resume past it.
 */
#include "llama.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void die(const char *msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static char *read_str(FILE *f) {
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) return NULL;
    char *s = (char *)xmalloc(n + 1);
    if (n && fread(s, 1, n, f) != n) { free(s); return NULL; }
    s[n] = 0;
    return s;
}

typedef struct {
    char *uuid;
    int target_index;
    int n_tools;
    char *prompt;
    int n_choices;
    char **choices;
} item_t;

static void free_item(item_t *it) {
    if (!it) return;
    free(it->uuid);
    free(it->prompt);
    if (it->choices) {
        for (int i = 0; i < it->n_choices; i++) free(it->choices[i]);
        free(it->choices);
    }
    memset(it, 0, sizeof(*it));
}

static bool load_item(FILE *f, item_t *it) {
    memset(it, 0, sizeof(*it));
    it->uuid = read_str(f);
    if (!it->uuid) return false;
    if (fread(&it->target_index, 4, 1, f) != 1 || fread(&it->n_tools, 4, 1, f) != 1) return false;
    it->prompt = read_str(f);
    uint32_t nc = 0;
    if (fread(&nc, 4, 1, f) != 1) return false;
    it->n_choices = (int)nc;
    it->choices = (char **)xmalloc(sizeof(char *) * nc);
    memset(it->choices, 0, sizeof(char *) * nc);
    for (uint32_t i = 0; i < nc; i++) {
        it->choices[i] = read_str(f);
        if (!it->choices[i]) return false;
    }
    return true;
}

static llama_token *tokenize(const struct llama_vocab *vocab, const char *text, bool add_special, int32_t *out_n) {
    int32_t n = -llama_tokenize(vocab, text, (int32_t)strlen(text), NULL, 0, add_special, true);
    if (n < 0) die("tokenize size failed");
    llama_token *toks = (llama_token *)xmalloc(sizeof(llama_token) * (size_t)n);
    if (llama_tokenize(vocab, text, (int32_t)strlen(text), toks, n, add_special, true) < 0) die("tokenize failed");
    *out_n = n;
    return toks;
}

/* Tokenize prompt+choice jointly and return the suffix after the prompt prefix.
 * Falls back to independently tokenized choice if the prompt is not a prefix
 * (rare BPE-boundary case); logs a count of mismatches. */
static int g_prefix_mismatch = 0;

static llama_token *choice_tokens(
    const struct llama_vocab *vocab,
    const llama_token *prompt, int32_t n_prompt,
    const char *prompt_text, const char *choice_text,
    int32_t *out_n
) {
    size_t lp = strlen(prompt_text), lc = strlen(choice_text);
    char *joint = (char *)xmalloc(lp + lc + 1);
    memcpy(joint, prompt_text, lp);
    memcpy(joint + lp, choice_text, lc);
    joint[lp + lc] = 0;
    int32_t n_joint = 0;
    llama_token *jt = tokenize(vocab, joint, false, &n_joint);
    free(joint);
    if (n_joint >= n_prompt && memcmp(jt, prompt, sizeof(llama_token) * (size_t)n_prompt) == 0) {
        int32_t n = n_joint - n_prompt;
        llama_token *out = (llama_token *)xmalloc(sizeof(llama_token) * (size_t)(n ? n : 1));
        if (n) memcpy(out, jt + n_prompt, sizeof(llama_token) * (size_t)n);
        free(jt);
        *out_n = n;
        return out;
    }
    g_prefix_mismatch++;
    free(jt);
    return tokenize(vocab, choice_text, false, out_n);
}

/* logits_mode: 0=none, 1=last token only, 2=every token */
static bool decode_tokens(
    struct llama_context *ctx,
    struct llama_batch_ext *batch,
    const llama_token *toks,
    int32_t n,
    llama_pos pos0,
    llama_seq_id seq_id,
    int logits_mode
) {
    if (n <= 0) return true;
    const uint32_t n_batch = llama_n_batch(ctx);
    int32_t done = 0;
    while (done < n) {
        int32_t n_cur = (int32_t)n_batch;
        if (n_cur > n - done) n_cur = n - done;
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < n_cur; i++) {
            int32_t idx = llama_batch_ext_add_token(batch, seq_id, toks[done + i]);
            if (idx < 0) return false;
            llama_pos pos = pos0 + done + i;
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) return false;
            int want = 0;
            if (logits_mode == 2) want = 1;
            else if (logits_mode == 1 && done + i == n - 1) want = 1;
            if (want && !llama_batch_ext_set_output_logits(batch, idx, true)) return false;
        }
        int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            fprintf(stderr, "llama_process failed rc=%d at pos %d n_cur=%d\n", rc, (int)(pos0 + done), n_cur);
            return false;
        }
        done += n_cur;
    }
    return true;
}

/* Evaluate the prompt once, attaching every token to sequences [0, n_seq).
 * Mid-sequence KV rewind is unreliable on Qwen3.5 hybrid (SSM) layers, so each
 * choice is later scored on its own sequence id instead of rewinding. */
static bool decode_prefix_shared(
    struct llama_context *ctx,
    struct llama_batch_ext *batch,
    const llama_token *toks,
    int32_t n,
    int n_seq
) {
    if (n <= 0) return true;
    const uint32_t n_batch = llama_n_batch(ctx);
    int32_t done = 0;
    while (done < n) {
        int32_t n_cur = (int32_t)n_batch;
        if (n_cur > n - done) n_cur = n - done;
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < n_cur; i++) {
            int32_t idx = llama_batch_ext_add_token(batch, 0, toks[done + i]);
            if (idx < 0) return false;
            for (int s = 1; s < n_seq; s++) {
                if (!llama_batch_ext_add_seq(batch, idx, (llama_seq_id)s)) return false;
            }
            llama_pos pos = done + i;
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) return false;
            if (done + i == n - 1 && !llama_batch_ext_set_output_logits(batch, idx, true)) return false;
        }
        int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            fprintf(stderr, "prefix llama_process failed rc=%d at %d n_cur=%d\n", rc, done, n_cur);
            return false;
        }
        done += n_cur;
    }
    return true;
}

static double log_softmax_at(const float *logits, int n_vocab, int idx) {
    if (idx < 0 || idx >= n_vocab) return -1e30;
    float maxv = logits[0];
    for (int i = 1; i < n_vocab; i++) if (logits[i] > maxv) maxv = logits[i];
    double sum = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        sum += exp((double)logits[i] - (double)maxv);
    }
    return ((double)logits[idx] - (double)maxv) - log(sum);
}

static void json_escape(FILE *o, const char *s) {
    fputc('"', o);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') { fputc('\\', o); fputc(c, o); }
        else if (c == '\n') fputs("\\n", o);
        else if (c == '\r') fputs("\\r", o);
        else if (c == '\t') fputs("\\t", o);
        else if (c < 0x20) fprintf(o, "\\u%04x", c);
        else fputc(c, o);
    }
    fputc('"', o);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}


static void write_heartbeat(const char *path, const char *uuid, uint32_t index,
                            int n_prompt, int target_index, int n_tools) {
    if (!path || !path[0]) return;
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "warning: cannot write heartbeat %s\n", path);
        return;
    }
    fprintf(f, "{\"uuid\":");
    json_escape(f, uuid);
    fprintf(f, ",\"index\":%u,\"n_prompt_tokens\":%d,\"target_index\":%d,\"n_tools\":%d}\n",
            index, n_prompt, target_index, n_tools);
    fflush(f);
    fclose(f);
}

static void clear_heartbeat(const char *path) {
    if (path && path[0]) unlink(path);
}

static void usage(const char *argv0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -i prompts.bin -o scores.jsonl "
        "[--threads N] [--ngl N] [--ctx N] [--batch N] [--limit N] [--resume] [--heartbeat PATH]\n", argv0);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *in_path = NULL;
    const char *out_path = NULL;
    int n_threads = 8;
    int n_ctx = 8192;
    int n_batch = 512;
    int n_gpu_layers = 0;
    int limit = 0;
    int resume = 0;
    const char *heartbeat_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "-i") && i + 1 < argc) in_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) n_batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--limit") && i + 1 < argc) limit = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ngl") && i + 1 < argc) n_gpu_layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--resume")) resume = 1;
        else if (!strcmp(argv[i], "--heartbeat") && i + 1 < argc) heartbeat_path = argv[++i];
        else { usage(argv[0]); return 1; }
    }
    if (!model_path || !in_path || !out_path) { usage(argv[0]); return 1; }

    /* Progress lines must appear immediately even when stderr is piped to tee. */
    setvbuf(stderr, NULL, _IOLBF, 0);

    /* resume set: load already-scored uuids */
    char **done_ids = NULL;
    int n_done = 0, cap_done = 0;
    if (resume) {
        FILE *p = fopen(out_path, "r");
        if (p) {
            char *line = NULL;
            size_t cap = 0;
            while (getline(&line, &cap, p) > 0) {
                char *u = strstr(line, "\"uuid\":");
                if (!u) continue;
                char *q1 = strchr(u + 7, '"');
                if (!q1) continue;
                char *q2 = strchr(q1 + 1, '"');
                if (!q2) continue;
                size_t n = (size_t)(q2 - q1 - 1);
                if (n_done >= cap_done) {
                    cap_done = cap_done ? cap_done * 2 : 1024;
                    done_ids = (char **)realloc(done_ids, sizeof(char *) * (size_t)cap_done);
                }
                done_ids[n_done] = (char *)xmalloc(n + 1);
                memcpy(done_ids[n_done], q1 + 1, n);
                done_ids[n_done][n] = 0;
                n_done++;
            }
            free(line);
            fclose(p);
            fprintf(stderr, "resume: %d already scored\n", n_done);
        }
    }

    FILE *in = fopen(in_path, "rb");
    if (!in) die("cannot open input");
    uint32_t n_items = 0;
    if (fread(&n_items, 4, 1, in) != 1) die("bad input header");
    fprintf(stderr, "items in file: %u\n", n_items);

    llama_backend_init();
    ggml_backend_load_all();
    {
        const char * bdir = getenv("GGML_BACKEND_DIR");
        if (!bdir) bdir = "/workspace/local-assistant-work/llamacpp/llama-b12907";
        ggml_backend_load_all_from_path(bdir);
        fprintf(stderr, "loaded ggml backends from %s\n", bdir);
    }
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers; /* 0 = CPU (default); 99 = full GPU offload */
    struct llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) die("failed to load model");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    fprintf(stderr, "model loaded, n_vocab=%d\n", n_vocab);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)n_ctx;
    cparams.n_batch = (uint32_t)n_batch;
    cparams.n_ubatch = (uint32_t)n_batch;
    cparams.n_seq_max = 4;
    cparams.kv_unified = true; /* needed to attach one prompt to 4 seqs */
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.no_perf = false;
    struct llama_context *ctx = llama_init_from_model(model, cparams);
    if (!ctx) die("failed to create context");
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    if (!batch) die("failed to init batch");

    float *saved_logits = (float *)xmalloc(sizeof(float) * (size_t)n_vocab);

    FILE *out = fopen(out_path, resume ? "a" : "w");
    if (!out) die("cannot open output");

    double t0 = now_s();
    long long tok_prompt = 0, tok_choice = 0;
    int scored = 0, skipped = 0, overflow = 0, rewind_fail = 0;
    int acc_correct = 0, accn_correct = 0;

    for (uint32_t i = 0; i < n_items; i++) {
        item_t it;
        if (!load_item(in, &it)) die("failed to read item");

        bool already = false;
        for (int d = 0; d < n_done; d++) {
            if (!strcmp(done_ids[d], it.uuid)) { already = true; break; }
        }
        if (already) { skipped++; free_item(&it); continue; }
        if (limit && scored >= limit) { free_item(&it); break; }

        int32_t n_prompt = 0;
        llama_token *prompt = tokenize(vocab, it.prompt, false, &n_prompt);
        if (n_prompt < 1) {
            fprintf(stderr, "empty prompt uuid=%s\n", it.uuid);
            fprintf(out, "{\"uuid\":"); json_escape(out, it.uuid);
            fprintf(out, ",\"target_index\":%d,\"n_tools\":%d,\"n_prompt_tokens\":%d,", it.target_index, it.n_tools, n_prompt);
            fprintf(out, "\"overflow\":false,\"empty_prompt\":true,\"pred_acc\":-1,\"pred_acc_norm\":-1}\n");
            fflush(out);
            free(prompt); free_item(&it);
            continue;
        }

        llama_token **ch_toks = (llama_token **)xmalloc(sizeof(llama_token *) * (size_t)it.n_choices);
        int32_t *ch_n = (int32_t *)xmalloc(sizeof(int32_t) * (size_t)it.n_choices);
        int max_choice = 0;
        bool bad = false;
        for (int c = 0; c < it.n_choices; c++) {
            ch_toks[c] = choice_tokens(vocab, prompt, n_prompt, it.prompt, it.choices[c], &ch_n[c]);
            if (ch_n[c] < 1) { fprintf(stderr, "empty choice %d uuid=%s\n", c, it.uuid); bad = true; }
            if (ch_n[c] > max_choice) max_choice = ch_n[c];
        }
        if (bad || n_prompt + max_choice + 1 > n_ctx) {
            overflow++;
            fprintf(stderr, "overflow or empty uuid=%s n_prompt=%d max_choice=%d ctx=%d\n",
                    it.uuid, n_prompt, max_choice, n_ctx);
            /* write a failed row so the count stays complete */
            fprintf(out, "{\"uuid\":"); json_escape(out, it.uuid);
            fprintf(out, ",\"target_index\":%d,\"n_tools\":%d,\"n_prompt_tokens\":%d,", it.target_index, it.n_tools, n_prompt);
            fprintf(out, "\"overflow\":true,\"pred_acc\":-1,\"pred_acc_norm\":-1}\n");
            fflush(out);
            clear_heartbeat(heartbeat_path);
            for (int c = 0; c < it.n_choices; c++) free(ch_toks[c]);
            free(ch_toks); free(ch_n); free(prompt); free_item(&it);
            continue;
        }

        if (it.n_choices > 4) die("n_choices > n_seq_max");
        write_heartbeat(heartbeat_path, it.uuid, i, n_prompt, it.target_index, it.n_tools);
        fprintf(stderr, "start [%u/%u] uuid=%s n_prompt=%d\n", i + 1, n_items, it.uuid, n_prompt);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (!decode_prefix_shared(ctx, batch, prompt, n_prompt, it.n_choices)) die("prompt decode failed");
        const float *lg = llama_get_logits_ith(ctx, -1);
        if (!lg) lg = llama_get_logits(ctx);
        if (!lg) die("no logits after prompt");
        memcpy(saved_logits, lg, sizeof(float) * (size_t)n_vocab);
        tok_prompt += n_prompt;

        double sums[8] = {0};
        double means[8] = {0};
        int pred_acc = 0, pred_accn = 0;
        for (int c = 0; c < it.n_choices; c++) {
            double lp = log_softmax_at(saved_logits, n_vocab, ch_toks[c][0]);
            /* Decode all but the last choice token in one batch so we get logits
             * for tokens 1..n-1 at prompt-processing speed, not 1-token gen speed. */
            if (ch_n[c] > 1) {
                if (!decode_tokens(ctx, batch, ch_toks[c], ch_n[c] - 1, n_prompt, (llama_seq_id)c, 2)) die("choice decode failed");
                for (int32_t t = 0; t < ch_n[c] - 1; t++) {
                    const float *logits = llama_get_logits_ith(ctx, t);
                    if (!logits) die("no logits for choice token");
                    lp += log_softmax_at(logits, n_vocab, ch_toks[c][t + 1]);
                }
            }
            sums[c] = lp;
            means[c] = lp / (double)ch_n[c];
            tok_choice += ch_n[c];
            if (c == 0 || sums[c] > sums[pred_acc]) pred_acc = c;
            if (c == 0 || means[c] > means[pred_accn]) pred_accn = c;
        }

        if (pred_acc == it.target_index) acc_correct++;
        if (pred_accn == it.target_index) accn_correct++;
        scored++;

        fprintf(out, "{\"uuid\":"); json_escape(out, it.uuid);
        fprintf(out, ",\"target_index\":%d,\"n_tools\":%d,\"n_prompt_tokens\":%d,\"n_choice_tokens\":[",
                it.target_index, it.n_tools, n_prompt);
        for (int c = 0; c < it.n_choices; c++) fprintf(out, "%s%d", c ? "," : "", ch_n[c]);
        fprintf(out, "],\"logprob_sum\":[");
        for (int c = 0; c < it.n_choices; c++) fprintf(out, "%s%.8f", c ? "," : "", sums[c]);
        fprintf(out, "],\"logprob_mean\":[");
        for (int c = 0; c < it.n_choices; c++) fprintf(out, "%s%.8f", c ? "," : "", means[c]);
        fprintf(out, "],\"pred_acc\":%d,\"pred_acc_norm\":%d,\"overflow\":false}\n", pred_acc, pred_accn);
        fflush(out);
        clear_heartbeat(heartbeat_path);

        if (scored % 20 == 0 || scored == 1) {
            double el = now_s() - t0;
            long long toks = tok_prompt + tok_choice;
            double tps = el > 0 ? (double)toks / el : 0;
            double acc = 100.0 * acc_correct / scored;
            double accn = 100.0 * accn_correct / scored;
            /* remaining estimate uses remaining items * avg tokens */
            int left = (int)n_items - (int)i - 1;
            double per = el / scored;
            fprintf(stderr, "[%d/%u] scored=%d skip=%d overflow=%d acc=%.1f acc_norm=%.1f "
                    "tps=%.1f elapsed=%.0fs eta=%.0fs rewind_fail=%d prefix_mismatch=%d\n",
                    (int)i + 1, n_items, scored, skipped, overflow, acc, accn, tps, el, per * (left > 0 ? left : 0),
                    rewind_fail, g_prefix_mismatch);
        }

        for (int c = 0; c < it.n_choices; c++) free(ch_toks[c]);
        free(ch_toks); free(ch_n); free(prompt); free_item(&it);
    }

    double elapsed = now_s() - t0;
    fclose(out);
    fclose(in);

    /* write meta next to scores */
    char meta_path[1024];
    snprintf(meta_path, sizeof(meta_path), "%s", out_path);
    /* replace .jsonl with _meta.json if possible */
    char *dot = strrchr(meta_path, '.');
    FILE *meta;
    if (dot && !strcmp(dot, ".jsonl")) {
        strcpy(dot, "_meta.json");
        meta = fopen(meta_path, "w");
    } else {
        meta = fopen("/tmp/w2c_mcq_meta.json", "w");
    }
    if (meta) {
        fprintf(meta,
            "{\n"
            "  \"model\": \"%s\",\n"
            "  \"input\": \"%s\",\n"
            "  \"n_items_file\": %u,\n"
            "  \"scored\": %d,\n"
            "  \"skipped_resume\": %d,\n"
            "  \"overflow\": %d,\n"
            "  \"rewind_fail\": %d,\n"
            "  \"prefix_mismatch\": %d,\n"
            "  \"acc\": %.8f,\n"
            "  \"acc_norm\": %.8f,\n"
            "  \"prompt_tokens\": %lld,\n"
            "  \"choice_tokens\": %lld,\n"
            "  \"elapsed_s\": %.3f,\n"
            "  \"tok_per_s\": %.3f,\n"
            "  \"threads\": %d,\n"
            "  \"n_ctx\": %d,\n"
            "  \"n_batch\": %d,\n"
            "  \"n_vocab\": %d\n"
            "}\n",
            model_path, in_path, n_items, scored, skipped, overflow, rewind_fail, g_prefix_mismatch,
            scored ? (double)acc_correct / scored : 0.0,
            scored ? (double)accn_correct / scored : 0.0,
            tok_prompt, tok_choice, elapsed,
            elapsed > 0 ? (double)(tok_prompt + tok_choice) / elapsed : 0.0,
            n_threads, n_ctx, n_batch, n_vocab);
        fclose(meta);
    }

    fprintf(stderr, "done scored=%d skip=%d overflow=%d acc=%.4f acc_norm=%.4f "
            "tokens=%lld elapsed=%.1fs tps=%.1f rewind_fail=%d prefix_mismatch=%d\n",
            scored, skipped, overflow,
            scored ? (double)acc_correct / scored : 0.0,
            scored ? (double)accn_correct / scored : 0.0,
            tok_prompt + tok_choice, elapsed,
            elapsed > 0 ? (double)(tok_prompt + tok_choice) / elapsed : 0.0,
            rewind_fail, g_prefix_mismatch);

    clear_heartbeat(heartbeat_path);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(saved_logits);
    for (int i = 0; i < n_done; i++) free(done_ids[i]);
    free(done_ids);
    return 0;
}
