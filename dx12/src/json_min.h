#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace dx12 {

class JsonValue {
public:
    enum class Type {
        Null,
        Bool,
        Number,
        String,
        Array,
        Object
    };

    using Array = std::vector<JsonValue>;
    using Object = std::map<std::string, JsonValue>;

    Type type = Type::Null;
    bool boolVal = false;
    double numVal = 0.0;
    std::string strVal;
    Array arrVal;
    Object objVal;

    bool isNull() const { return type == Type::Null; }
    bool isBool() const { return type == Type::Bool; }
    bool isNumber() const { return type == Type::Number; }
    bool isString() const { return type == Type::String; }
    bool isArray() const { return type == Type::Array; }
    bool isObject() const { return type == Type::Object; }

    int asInt(int def = 0) const {
        return type == Type::Number ? static_cast<int>(numVal) : def;
    }
    uint32_t asUInt(uint32_t def = 0) const {
        return (type == Type::Number && numVal >= 0.0) ? static_cast<uint32_t>(numVal) : def;
    }
    double asDouble(double def = 0.0) const {
        return type == Type::Number ? numVal : def;
    }
    float asFloat(float def = 0.0f) const {
        return type == Type::Number ? static_cast<float>(numVal) : def;
    }
    bool asBool(bool def = false) const {
        return type == Type::Bool ? boolVal : def;
    }
    const std::string& asString() const {
        static const std::string kEmpty;
        return type == Type::String ? strVal : kEmpty;
    }

    size_t size() const {
        if (type == Type::Array) return arrVal.size();
        if (type == Type::Object) return objVal.size();
        return 0;
    }

    bool hasKey(const std::string& key) const {
        return type == Type::Object && objVal.find(key) != objVal.end();
    }

    const JsonValue& operator[](const std::string& key) const {
        static const JsonValue kNull;
        if (type != Type::Object) return kNull;
        auto it = objVal.find(key);
        return (it != objVal.end()) ? it->second : kNull;
    }

    const JsonValue& operator[](size_t idx) const {
        static const JsonValue kNull;
        if (type != Type::Array || idx >= arrVal.size()) return kNull;
        return arrVal[idx];
    }
};

namespace detail {

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : ptr_(data), end_(data + len) {}

    bool parse(JsonValue& out, std::string& err) {
        skipWs();
        if (!parseValue(out, err)) return false;
        skipWs();
        return true;
    }

private:
    const char* ptr_;
    const char* end_;

    void skipWs() {
        while (ptr_ < end_ && (*ptr_ == ' ' || *ptr_ == '\t' || *ptr_ == '\n' || *ptr_ == '\r')) {
            ++ptr_;
        }
    }

    static void appendUtf8(std::string& s, uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            s.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            s.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parseHex4(uint32_t& out) {
        if (ptr_ + 4 > end_) return false;
        out = 0;
        for (int i = 0; i < 4; i++) {
            char c = ptr_[i];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        ptr_ += 4;
        return true;
    }

    bool parseString(std::string& out, std::string& err) {
        if (ptr_ >= end_ || *ptr_ != '"') {
            err = "Expected '\"' while parsing JSON string.";
            return false;
        }
        ++ptr_;
        out.clear();
        while (ptr_ < end_) {
            char c = *ptr_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (ptr_ >= end_) {
                    err = "Unterminated escape sequence in JSON string.";
                    return false;
                }
                char esc = *ptr_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parseHex4(cp)) {
                            err = "Invalid \\uXXXX escape in JSON string.";
                            return false;
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu && ptr_ + 2 <= end_ && ptr_[0] == '\\' && ptr_[1] == 'u') {
                            const char* save = ptr_;
                            ptr_ += 2;
                            uint32_t low = 0;
                            if (parseHex4(low) && low >= 0xDC00u && low <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            } else {
                                ptr_ = save;
                            }
                        }
                        appendUtf8(out, cp);
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "Unterminated JSON string.";
        return false;
    }

    bool parseNumber(JsonValue& out, std::string& err) {
        const char* start = ptr_;
        if (*ptr_ == '-') ++ptr_;
        while (ptr_ < end_ && std::isdigit(static_cast<unsigned char>(*ptr_))) ++ptr_;
        if (ptr_ < end_ && *ptr_ == '.') {
            ++ptr_;
            while (ptr_ < end_ && std::isdigit(static_cast<unsigned char>(*ptr_))) ++ptr_;
        }
        if (ptr_ < end_ && (*ptr_ == 'e' || *ptr_ == 'E')) {
            ++ptr_;
            if (ptr_ < end_ && (*ptr_ == '+' || *ptr_ == '-')) ++ptr_;
            while (ptr_ < end_ && std::isdigit(static_cast<unsigned char>(*ptr_))) ++ptr_;
        }
        if (ptr_ == start) {
            err = "Invalid JSON number.";
            return false;
        }
        std::string tmp(start, ptr_);
        char* endPtr = nullptr;
        out.type = JsonValue::Type::Number;
        out.numVal = std::strtod(tmp.c_str(), &endPtr);
        return true;
    }

    bool parseValue(JsonValue& out, std::string& err) {
        skipWs();
        if (ptr_ >= end_) {
            err = "Unexpected end of JSON input.";
            return false;
        }
        char c = *ptr_;
        if (c == '{') {
            ++ptr_;
            out = JsonValue{};
            out.type = JsonValue::Type::Object;
            skipWs();
            if (ptr_ < end_ && *ptr_ == '}') {
                ++ptr_;
                return true;
            }
            while (ptr_ < end_) {
                skipWs();
                std::string key;
                if (!parseString(key, err)) return false;
                skipWs();
                if (ptr_ >= end_ || *ptr_ != ':') {
                    err = "Expected ':' in JSON object.";
                    return false;
                }
                ++ptr_;
                JsonValue val;
                if (!parseValue(val, err)) return false;
                out.objVal.emplace(std::move(key), std::move(val));
                skipWs();
                if (ptr_ < end_ && *ptr_ == ',') {
                    ++ptr_;
                    continue;
                }
                if (ptr_ < end_ && *ptr_ == '}') {
                    ++ptr_;
                    return true;
                }
                err = "Expected ',' or '}' in JSON object.";
                return false;
            }
            err = "Unterminated JSON object.";
            return false;
        }
        if (c == '[') {
            ++ptr_;
            out = JsonValue{};
            out.type = JsonValue::Type::Array;
            skipWs();
            if (ptr_ < end_ && *ptr_ == ']') {
                ++ptr_;
                return true;
            }
            while (ptr_ < end_) {
                JsonValue val;
                if (!parseValue(val, err)) return false;
                out.arrVal.push_back(std::move(val));
                skipWs();
                if (ptr_ < end_ && *ptr_ == ',') {
                    ++ptr_;
                    continue;
                }
                if (ptr_ < end_ && *ptr_ == ']') {
                    ++ptr_;
                    return true;
                }
                err = "Expected ',' or ']' in JSON array.";
                return false;
            }
            err = "Unterminated JSON array.";
            return false;
        }
        if (c == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::String;
            return parseString(out.strVal, err);
        }
        if (c == 't' && ptr_ + 4 <= end_ && std::string(ptr_, 4) == "true") {
            ptr_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::Bool;
            out.boolVal = true;
            return true;
        }
        if (c == 'f' && ptr_ + 5 <= end_ && std::string(ptr_, 5) == "false") {
            ptr_ += 5;
            out = JsonValue{};
            out.type = JsonValue::Type::Bool;
            out.boolVal = false;
            return true;
        }
        if (c == 'n' && ptr_ + 4 <= end_ && std::string(ptr_, 4) == "null") {
            ptr_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            out = JsonValue{};
            return parseNumber(out, err);
        }
        err = std::string("Unexpected character in JSON: '") + c + "'";
        return false;
    }
};

} // namespace detail

inline bool parseJson(const char* data, size_t len, JsonValue& out, std::string& err) {
    detail::JsonParser parser(data, len);
    return parser.parse(out, err);
}

inline bool parseJson(const std::string& text, JsonValue& out, std::string& err) {
    return parseJson(text.data(), text.size(), out, err);
}

} // namespace dx12
