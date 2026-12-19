#pragma once
// ============================================================================
// tekken_detok.hpp — Zero-Python O(1) Native C++20 Tekken Detokenizer
// Parses Mistral tekken.json directly (~25 ms in parallel with GPU load):
//   - IDs [0 .. num_special-1]: control/special tokens (emit empty string)
//   - IDs [num_special .. V-1]: base64-decoded raw UTF-8 token_bytes
//   - StreamDetok: exact streaming UTF-8 assembler holding back incomplete
//     trailing multi-byte sequences so SSE deltas never split UTF-8 codepoints!
// ============================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace nemochonk {

class TekkenDetokenizer {
public:
    bool load(const std::string& tekken_json_path) {
        std::ifstream f(tekken_json_path, std::ios::binary | std::ios::ate);
        if (!f) {
            fprintf(stderr, "[tekken_detok] cannot open %s\n", tekken_json_path.c_str());
            return false;
        }
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::string s(sz, '\0');
        if (!f.read(s.data(), (std::streamsize)sz)) return false;

        // Read default_num_special_tokens (default 1000) and default_vocab_size (default 262144)
        uint32_t num_special = 1000u;
        uint32_t vocab_size  = 262144u;
        if (size_t p = s.find("\"default_num_special_tokens\""); p != std::string::npos) {
            p = s.find(':', p);
            if (p != std::string::npos) num_special = (uint32_t)std::strtoul(s.c_str() + p + 1, nullptr, 10);
        }
        if (size_t p = s.find("\"default_vocab_size\""); p != std::string::npos) {
            p = s.find(':', p);
            if (p != std::string::npos) vocab_size = (uint32_t)std::strtoul(s.c_str() + p + 1, nullptr, 10);
        }
        num_special_ = num_special;
        vocab_.assign(vocab_size, std::string{});

        // Base64 decode lookup table
        int8_t b64[256];
        std::memset(b64, -1, sizeof(b64));
        for (int i = 0; i < 26; ++i) { b64['A' + i] = (int8_t)i; b64['a' + i] = (int8_t)(26 + i); }
        for (int i = 0; i < 10; ++i) { b64['0' + i] = (int8_t)(52 + i); }
        b64[(unsigned char)'+'] = 62;
        b64[(unsigned char)'/'] = 63;

        auto b64_decode = [&](const char* ptr, size_t len) -> std::string {
            std::string out;
            out.reserve((len * 3) / 4 + 1);
            uint32_t val = 0;
            int valb = -8;
            for (size_t i = 0; i < len; ++i) {
                unsigned char c = (unsigned char)ptr[i];
                if (c == '=') break;
                int8_t d = b64[c];
                if (d < 0) continue;
                val = (val << 6) | (uint32_t)d;
                valb += 6;
                if (valb >= 0) {
                    out.push_back((char)((val >> valb) & 0xFFu));
                    valb -= 8;
                }
            }
            return out;
        };

        // Locate "vocab": [ ... ]
        size_t pos = s.find("\"vocab\"");
        if (pos == std::string::npos) {
            fprintf(stderr, "[tekken_detok] missing \"vocab\" key\n");
            return false;
        }
        pos = s.find('[', pos);
        if (pos == std::string::npos) return false;
        ++pos;

        // Tight single-pass scan of vocab entries: {"rank": R, "token_bytes": "B64", ...}
        const char* data = s.data();
        const size_t n = s.size();
        uint32_t loaded = 0u;
        while (pos < n) {
            // Skip to '{' or ']'
            while (pos < n && data[pos] != '{' && data[pos] != ']') ++pos;
            if (pos >= n || data[pos] == ']') break;
            ++pos;

            int32_t rank = -1;
            const char* tb_ptr = nullptr;
            size_t tb_len = 0;

            while (pos < n && data[pos] != '}') {
                skip_ws(s, pos);
                if (pos >= n || data[pos] == '}') break;
                if (data[pos] == ',') { ++pos; continue; }
                if (data[pos] != '"') { ++pos; continue; }
                size_t kstart = pos + 1;
                size_t kend = s.find('"', kstart);
                if (kend == std::string::npos) break;
                size_t klen = kend - kstart;
                pos = kend + 1;
                skip_ws(s, pos);
                if (pos < n && data[pos] == ':') ++pos;
                skip_ws(s, pos);

                if (klen == 4 && std::memcmp(data + kstart, "rank", 4) == 0) {
                    char* endp = nullptr;
                    rank = (int32_t)std::strtol(data + pos, &endp, 10);
                    if (endp && endp > data + pos) pos = (size_t)(endp - data);
                } else if (klen == 11 && std::memcmp(data + kstart, "token_bytes", 11) == 0 && pos < n && data[pos] == '"') {
                    tb_ptr = data + pos + 1;
                    size_t vend = s.find('"', pos + 1);
                    if (vend == std::string::npos) break;
                    tb_len = vend - (pos + 1);
                    pos = vend + 1;
                } else {
                    // Skip arbitrary JSON value (string, number, bool, null)
                    if (pos < n && data[pos] == '"') {
                        ++pos;
                        while (pos < n) {
                            if (data[pos] == '\\') { pos += 2; continue; }
                            if (data[pos] == '"') { ++pos; break; }
                            ++pos;
                        }
                    } else {
                        while (pos < n && data[pos] != ',' && data[pos] != '}') ++pos;
                    }
                }
            }
            if (pos < n && data[pos] == '}') ++pos;

            if (rank >= 0 && tb_ptr != nullptr) {
                uint32_t tid = num_special_ + (uint32_t)rank;
                if (tid < vocab_.size()) {
                    vocab_[tid] = b64_decode(tb_ptr, tb_len);
                    ++loaded;
                }
            }
        }

        fprintf(stderr, "[tekken_detok] Loaded %u Tekken vocab entries (num_special=%u, total=%zu)\n",
                loaded, num_special_, vocab_.size());
        return loaded > 100000u;
    }

    const std::string& bytes_of(int32_t tid) const {
        static const std::string empty;
        if (tid < (int32_t)num_special_ || (size_t)tid >= vocab_.size()) return empty;
        return vocab_[(size_t)tid];
    }

    static void skip_ws(const std::string& s, size_t& pos) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }

    static bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < s.size()) {
                char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 <= s.size()) {
                            uint32_t cp = (uint32_t)std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16);
                            pos += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() &&
                                s[pos] == '\\' && s[pos + 1] == 'u') {
                                uint32_t lo = (uint32_t)std::strtoul(s.substr(pos + 2, 4).c_str(), nullptr, 16);
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                    pos += 6;
                                }
                            }
                            append_utf8(out, cp);
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back((char)cp);
        } else if (cp < 0x800u) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

private:
    uint32_t num_special_ = 1000u;
    std::vector<std::string> vocab_;
};

// Streaming UTF-8 decoder: buffers incomplete multi-byte trailing sequences across tokens!
struct StreamDetok {
    std::string pending;

    void clear() { pending.clear(); }

    std::string push_bytes(const std::string& raw) {
        if (raw.empty()) return {};
        pending.append(raw);
        size_t n = pending.size();
        size_t valid_end = 0;
        size_t i = 0;
        while (i < n) {
            unsigned char b = (unsigned char)pending[i];
            size_t need = 1;
            if (b < 0x80u) need = 1;
            else if ((b & 0xE0u) == 0xC0u) need = 2;
            else if ((b & 0xF0u) == 0xE0u) need = 3;
            else if ((b & 0xF8u) == 0xF0u) need = 4;
            else {
                // Invalid leading byte -> emit replacement char U+FFFD
                ++i;
                valid_end = i;
                continue;
            }
            if (i + need > n) break; // Incomplete trailing UTF-8 sequence — wait for next token!
            bool ok = true;
            for (size_t k = 1; k < need; ++k) {
                if (((unsigned char)pending[i + k] & 0xC0u) != 0x80u) { ok = false; break; }
            }
            if (!ok) {
                ++i;
                valid_end = i;
                continue;
            }
            i += need;
            valid_end = i;
        }
        if (valid_end == 0) return {};
        std::string out = sanitize_utf8(pending.data(), valid_end);
        pending.erase(0, valid_end);
        return out;
    }

    std::string flush() {
        if (pending.empty()) return {};
        std::string out = sanitize_utf8(pending.data(), pending.size());
        pending.clear();
        return out;
    }

private:
    static std::string sanitize_utf8(const char* p, size_t n) {
        std::string out;
        out.reserve(n);
        size_t i = 0;
        while (i < n) {
            unsigned char b = (unsigned char)p[i];
            if (b < 0x80u) { out.push_back((char)b); ++i; continue; }
            size_t need = ((b & 0xE0u) == 0xC0u) ? 2 :
                          ((b & 0xF0u) == 0xE0u) ? 3 :
                          ((b & 0xF8u) == 0xF0u) ? 4 : 0;
            bool ok = (need > 0 && i + need <= n);
            for (size_t k = 1; ok && k < need; ++k) {
                if (((unsigned char)p[i + k] & 0xC0u) != 0x80u) ok = false;
            }
            if (ok) {
                out.append(p + i, need);
                i += need;
            } else {
                out.append("\xEF\xBF\xBD"); // U+FFFD
                ++i;
            }
        }
        return out;
    }
};

} // namespace nemochonk
