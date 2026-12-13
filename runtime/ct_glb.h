// s13i/s13j: a small, self-contained GLB (glTF 2.0 binary) reader for the controller models the VR runtime hands us
// (XR_EXT_render_model). s13j: nodes stay separate (parent, rest local transform, name, their primitives; vertices are in
// the mesh's own space), with UVs, materials (base colour factor + base colour texture -> embedded image bytes) and the
// image decoder's output type (Tex, with a box-filter mip chain). No skins. Written for this project; no third-party code.
#pragma once
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ctglb {

struct Vertex {
    float p[3];
    float n[3];
    float uv[2];
};
struct Prim { uint32_t firstIndex = 0, indexCount = 0; int material = -1, node = 0; };
struct Material { float base[4] = {1, 1, 1, 1}; int image = -1; const char* alphaMode = "OPAQUE"; };
struct ImageRef { const uint8_t* data = nullptr; size_t size = 0; std::string mime; };   // points into the GLB buffer (valid while it lives)
struct NodeRest {
    std::string name;
    int parent = -1;
    float local[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};   // rest local transform, column-major
    float scale[3] = {1, 1, 1};
};
struct Tex {   // decoded RGBA8 with its mip chain (all levels concatenated, level 0 first)
    uint32_t w = 0, h = 0, levels = 0, srcW = 0, srcH = 0;
    std::vector<uint8_t> px;
    std::vector<uint32_t> off;   // byte offset of each level
    size_t bytes() const { return px.size(); }
};
// every mip level of an RGBA8 image by 2x2 box filter; the top levels are dropped until the biggest side is <= maxDim
inline void build_mips(const uint8_t* rgba, uint32_t w, uint32_t h, uint32_t maxDim, Tex& out) {
    out = Tex();
    out.srcW = w;
    out.srcH = h;
    std::vector<std::vector<uint8_t>> lv;
    std::vector<uint32_t> lw, lh;
    lv.emplace_back(rgba, rgba + size_t(w) * h * 4);
    lw.push_back(w);
    lh.push_back(h);
    while (lw.back() > 1 || lh.back() > 1) {
        const uint32_t pw = lw.back(), ph = lh.back(), nw = pw > 1 ? pw / 2 : 1, nh = ph > 1 ? ph / 2 : 1;
        std::vector<uint8_t> nx(size_t(nw) * nh * 4);
        const auto& pv = lv.back();
        for (uint32_t y = 0; y < nh; ++y)
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t x0 = x * 2 < pw ? x * 2 : pw - 1, x1 = x * 2 + 1 < pw ? x * 2 + 1 : pw - 1;
                const uint32_t y0 = y * 2 < ph ? y * 2 : ph - 1, y1 = y * 2 + 1 < ph ? y * 2 + 1 : ph - 1;
                for (int c = 0; c < 4; ++c) {
                    const uint32_t sum = pv[(size_t(y0) * pw + x0) * 4 + c] + pv[(size_t(y0) * pw + x1) * 4 + c] + pv[(size_t(y1) * pw + x0) * 4 + c] + pv[(size_t(y1) * pw + x1) * 4 + c];
                    nx[(size_t(y) * nw + x) * 4 + c] = uint8_t((sum + 2) / 4);
                }
            }
        lv.push_back(std::move(nx));
        lw.push_back(nw);
        lh.push_back(nh);
    }
    size_t first = 0;
    while (first + 1 < lv.size() && (lw[first] > maxDim || lh[first] > maxDim)) ++first;
    for (size_t i = first; i < lv.size(); ++i) {
        out.off.push_back(uint32_t(out.px.size()));
        out.px.insert(out.px.end(), lv[i].begin(), lv[i].end());
    }
    out.w = lw[first];
    out.h = lh[first];
    out.levels = uint32_t(lv.size() - first);
}

struct Json {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    double num = 0;
    bool b = false;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;
    const Json* get(const char* k) const {
        if (t != Obj) return nullptr;
        for (const auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
    const Json* at(size_t i) const { return t == Arr && i < a.size() ? &a[i] : nullptr; }
    bool isNum() const { return t == Num; }
};

class JsonParser {
public:
    JsonParser(const char* d, size_t n) : p_(d), e_(d + n) {}
    bool parse(Json& out) {
        if (!value(out, 0)) return false;
        ws();
        return true;
    }
private:
    const char* p_;
    const char* e_;
    void ws() { while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_; }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if (size_t(e_ - p_) < n || std::strncmp(p_, w, n) != 0) return false;
        p_ += n;
        return true;
    }
    bool str(std::string& out) {
        if (p_ >= e_ || *p_ != '"') return false;
        ++p_;
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) return false;
                switch (*p_) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u':
                        if (e_ - p_ < 5) return false;
                        p_ += 4;
                        out += '?';
                        break;
                    default: out += *p_; break;
                }
                ++p_;
            } else {
                out += *p_++;
            }
        }
        if (p_ >= e_) return false;
        ++p_;
        return true;
    }
    bool value(Json& v, int depth) {
        if (depth > 64) return false;
        ws();
        if (p_ >= e_) return false;
        const char c = *p_;
        if (c == '{') {
            ++p_;
            v.t = Json::Obj;
            ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            for (;;) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (p_ >= e_ || *p_ != ':') return false;
                ++p_;
                v.o.emplace_back(std::move(k), Json());
                if (!value(v.o.back().second, depth + 1)) return false;
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; return true; }
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            v.t = Json::Arr;
            ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            for (;;) {
                v.a.emplace_back();
                if (!value(v.a.back(), depth + 1)) return false;
                ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; return true; }
                return false;
            }
        }
        if (c == '"') { v.t = Json::Str; return str(v.s); }
        if (c == 't') { v.t = Json::Bool; v.b = true; return lit("true"); }
        if (c == 'f') { v.t = Json::Bool; v.b = false; return lit("false"); }
        if (c == 'n') { v.t = Json::Null; return lit("null"); }
        const char* q = p_;
        while (q < e_ && (std::isdigit((unsigned char)*q) || *q == '-' || *q == '+' || *q == '.' || *q == 'e' || *q == 'E')) ++q;
        if (q == p_) return false;
        const std::string tok(p_, q);
        v.t = Json::Num;
        v.num = std::strtod(tok.c_str(), nullptr);
        p_ = q;
        return true;
    }
};

// 4x4 column-major, double
struct M4 {
    double m[16];
    static M4 identity() { M4 r{}; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0; return r; }
};
inline M4 mul(const M4& a, const M4& b) {
    M4 r{};
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + rr] * b.m[c * 4 + k];
            r.m[c * 4 + rr] = s;
        }
    return r;
}

struct Accessor {
    const uint8_t* base = nullptr;
    size_t count = 0, stride = 0;
    int comp = 0, ncomp = 0;
    bool norm = false;
};

constexpr size_t kMaxNodes = 256;
struct Scene {
    std::vector<Vertex> verts;   // mesh space (no node transform)
    std::vector<uint32_t> idx;   // absolute vertex numbers
    std::vector<Prim> prims;
    std::vector<Material> mats;
    std::vector<ImageRef> images;
    std::vector<Tex> tex;        // per image (w == 0: none); filled by the host
    std::vector<NodeRest> nodes; // all glTF nodes
    std::vector<int> order;      // visited nodes, parents before children
    std::vector<int> animNode;   // runtime animation state k -> node index (-1: no such node); filled by the host
    float bmin[3] = {0, 0, 0}, bmax[3] = {0, 0, 0};   // of the rest pose
};

class Loader : public Scene {
public:
    unsigned primitives = 0, nodesVisited = 0;
    std::string err;

    bool load(const uint8_t* data, size_t size) {
        *static_cast<Scene*>(this) = Scene();
        bmin[0] = bmin[1] = bmin[2] = 1e30f;
        bmax[0] = bmax[1] = bmax[2] = -1e30f;
        if (size < 20) return fail("GLB shorter than its header");
        uint32_t magic, version, length;
        std::memcpy(&magic, data, 4);
        std::memcpy(&version, data + 4, 4);
        std::memcpy(&length, data + 8, 4);
        if (magic != 0x46546C67u) return fail("not a GLB (no glTF magic)");
        if (version != 2) return fail("GLB version is not 2");
        if (length > size) length = uint32_t(size);
        const uint8_t* json = nullptr;
        size_t jsonLen = 0;
        size_t off = 12;
        while (off + 8 <= length) {
            uint32_t clen, ctype;
            std::memcpy(&clen, data + off, 4);
            std::memcpy(&ctype, data + off + 4, 4);
            off += 8;
            if (clen > length - off) return fail("GLB chunk runs past the end");
            if (ctype == 0x4E4F534Au && !json) { json = data + off; jsonLen = clen; }
            else if (ctype == 0x004E4942u && !bin_) { bin_ = data + off; binLen_ = clen; }
            off += (clen + 3u) & ~3u;
        }
        if (!json) return fail("GLB has no JSON chunk");
        JsonParser jp(reinterpret_cast<const char*>(json), jsonLen);
        if (!jp.parse(root_)) return fail("glTF JSON does not parse");
        if (root_.t != Json::Obj) return fail("glTF JSON root is not an object");
        const Json* nodes = root_.get("nodes");
        if (!nodes || nodes->t != Json::Arr) return fail("glTF has no nodes");
        std::vector<int> roots;
        const Json* scenes = root_.get("scenes");
        const Json* sc = nullptr;
        if (scenes && scenes->t == Json::Arr && !scenes->a.empty()) {
            size_t si = 0;
            if (const Json* s = root_.get("scene")) if (s->isNum() && s->num >= 0 && size_t(s->num) < scenes->a.size()) si = size_t(s->num);
            sc = scenes->at(si);
        }
        if (sc) {
            if (const Json* rn = sc->get("nodes"))
                for (const auto& r : rn->a) if (r.isNum()) roots.push_back(int(r.num));
        }
        if (roots.empty()) {   // no scene: every node nobody lists as a child
            std::vector<char> child(nodes->a.size(), 0);
            for (const auto& n : nodes->a)
                if (const Json* ch = n.get("children")) for (const auto& c : ch->a) if (c.isNum() && c.num >= 0 && size_t(c.num) < child.size()) child[size_t(c.num)] = 1;
            for (size_t i = 0; i < child.size(); ++i) if (!child[i]) roots.push_back(int(i));
        }
        if (nodes->a.size() > kMaxNodes) return fail("more than 256 nodes");
        Scene::nodes.assign(nodes->a.size(), NodeRest());
        for (size_t i = 0; i < nodes->a.size(); ++i) {
            const Json& nj = nodes->a[i];
            if (const Json* nm = nj.get("name")) if (nm->t == Json::Str) Scene::nodes[i].name = nm->s;
            const M4 lm = local(nj);
            for (int k = 0; k < 16; ++k) Scene::nodes[i].local[k] = float(lm.m[k]);
            for (int c = 0; c < 3; ++c)
                Scene::nodes[i].scale[c] = float(std::sqrt(lm.m[c * 4] * lm.m[c * 4] + lm.m[c * 4 + 1] * lm.m[c * 4 + 1] + lm.m[c * 4 + 2] * lm.m[c * 4 + 2]));
        }
        if (!materials()) return false;
        for (int r : roots) if (!node(r, M4::identity(), 0, -1)) return false;
        if (verts.empty() || idx.empty()) return fail("the glTF has no triangles");
        return true;
    }

private:
    Json root_;
    const uint8_t* bin_ = nullptr;
    size_t binLen_ = 0;
    bool fail(const char* e) { err = e; return false; }

    bool materials() {
        const Json* imgs = root_.get("images");
        const Json* views = root_.get("bufferViews");
        if (imgs && imgs->t == Json::Arr) {
            for (const auto& im : imgs->a) {
                ImageRef r;
                const Json* bv = im.get("bufferView");
                const Json* mt = im.get("mimeType");
                if (mt && mt->t == Json::Str) r.mime = mt->s;
                if (bv && bv->isNum() && views && bin_) {
                    const Json* v = views->at(size_t(bv->num < 0 ? 1000000 : bv->num));
                    const Json* vo = v ? v->get("byteOffset") : nullptr;
                    const Json* vl = v ? v->get("byteLength") : nullptr;
                    const size_t o = vo && vo->isNum() ? size_t(vo->num) : 0, l = vl && vl->isNum() ? size_t(vl->num) : 0;
                    if (v && l && o + l <= binLen_) { r.data = bin_ + o; r.size = l; }
                }
                images.push_back(std::move(r));
            }
        }
        const Json* texs = root_.get("textures");
        const Json* mats = root_.get("materials");
        if (mats && mats->t == Json::Arr) {
            for (const auto& mj : mats->a) {
                Material m;
                if (const Json* am = mj.get("alphaMode")) if (am->t == Json::Str) m.alphaMode = am->s == "BLEND" ? "BLEND" : am->s == "MASK" ? "MASK" : "OPAQUE";
                if (const Json* pbr = mj.get("pbrMetallicRoughness")) {
                    if (const Json* bf = pbr->get("baseColorFactor")) if (bf->t == Json::Arr && bf->a.size() == 4) for (int i = 0; i < 4; ++i) m.base[i] = float(bf->a[size_t(i)].num);
                    if (const Json* bt = pbr->get("baseColorTexture")) {
                        const Json* ti = bt->get("index");
                        const Json* t = ti && ti->isNum() && texs ? texs->at(size_t(ti->num < 0 ? 1000000 : ti->num)) : nullptr;
                        const Json* src = t ? t->get("source") : nullptr;
                        if (src && src->isNum() && src->num >= 0 && size_t(src->num) < images.size()) m.image = int(src->num);
                    }
                }
                Scene::mats.push_back(m);
            }
        }
        return true;
    }

    bool accessor(int ai, Accessor& out, int wantN, bool allowNorm = false) {
        const Json* accs = root_.get("accessors");
        const Json* views = root_.get("bufferViews");
        if (!accs || !views || ai < 0) return fail("bad accessor index");
        const Json* a = accs->at(size_t(ai));
        if (!a) return fail("accessor index out of range");
        const Json* bv = a->get("bufferView");
        const Json* ct = a->get("componentType");
        const Json* cnt = a->get("count");
        const Json* ty = a->get("type");
        if (!bv || !ct || !cnt || !ty || !bv->isNum() || !ct->isNum() || !cnt->isNum() || ty->t != Json::Str) return fail("accessor without bufferView/type (sparse/zero accessors are not supported)");
        if (a->get("sparse")) return fail("sparse accessors are not supported");
        bool norm = false;
        if (const Json* nm = a->get("normalized")) if (nm->t == Json::Bool && nm->b) norm = true;
        if (norm && !allowNorm) return fail("normalized accessors are not supported");
        const Json* v = views->at(size_t(bv->num));
        if (!v) return fail("bufferView index out of range");
        const Json* vb = v->get("buffer");
        if (vb && vb->isNum() && int(vb->num) != 0) return fail("buffer index other than 0");
        const Json* vo = v->get("byteOffset");
        const Json* vl = v->get("byteLength");
        const Json* vs = v->get("byteStride");
        const Json* ao = a->get("byteOffset");
        const size_t voff = vo && vo->isNum() ? size_t(vo->num) : 0;
        const size_t vlen = vl && vl->isNum() ? size_t(vl->num) : 0;
        const size_t aoff = ao && ao->isNum() ? size_t(ao->num) : 0;
        int n = 0;
        if (ty->s == "SCALAR") n = 1; else if (ty->s == "VEC2") n = 2; else if (ty->s == "VEC3") n = 3; else if (ty->s == "VEC4") n = 4;
        else return fail("accessor type not supported");
        if (wantN && n != wantN) return fail("accessor has the wrong number of components");
        const int comp = int(ct->num);
        size_t csz = 0;
        if (comp == 5126 || comp == 5125) csz = 4; else if (comp == 5123) csz = 2; else if (comp == 5121) csz = 1;
        else return fail("accessor component type not supported");
        out.comp = comp;
        out.norm = norm;
        out.ncomp = n;
        out.count = size_t(cnt->num);
        out.stride = vs && vs->isNum() && vs->num > 0 ? size_t(vs->num) : csz * size_t(n);
        if (!bin_) return fail("GLB has no BIN chunk");
        if (voff + vlen > binLen_) return fail("bufferView runs past the BIN chunk");
        if (out.count == 0) return fail("empty accessor");
        const size_t last = aoff + (out.count - 1) * out.stride + csz * size_t(n);
        if (last > vlen) return fail("accessor runs past its bufferView");
        out.base = bin_ + voff + aoff;
        return true;
    }
    static double comp(const Accessor& a, size_t i, int c) {
        const uint8_t* p = a.base + i * a.stride;
        switch (a.comp) {
            case 5126: { float f; std::memcpy(&f, p + 4 * c, 4); return f; }
            case 5125: { uint32_t u; std::memcpy(&u, p + 4 * c, 4); return u; }
            case 5123: { uint16_t u; std::memcpy(&u, p + 2 * c, 2); return u; }
            default: return p[c];
        }
    }

    static M4 local(const Json& n) {
        M4 r = M4::identity();
        if (const Json* m = n.get("matrix")) {
            if (m->t == Json::Arr && m->a.size() == 16) for (int i = 0; i < 16; ++i) r.m[i] = m->a[size_t(i)].num;
            return r;
        }
        double t[3] = {0, 0, 0}, q[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
        if (const Json* v = n.get("translation")) if (v->a.size() == 3) for (int i = 0; i < 3; ++i) t[i] = v->a[size_t(i)].num;
        if (const Json* v = n.get("rotation")) if (v->a.size() == 4) for (int i = 0; i < 4; ++i) q[i] = v->a[size_t(i)].num;
        if (const Json* v = n.get("scale")) if (v->a.size() == 3) for (int i = 0; i < 3; ++i) s[i] = v->a[size_t(i)].num;
        const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        if (len > 1e-9) for (double& c : q) c /= len;
        const double x = q[0], y = q[1], z = q[2], w = q[3];
        const double R[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)},
                                {2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)},
                                {2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)}};
        for (int c = 0; c < 3; ++c)
            for (int rr = 0; rr < 3; ++rr) r.m[c * 4 + rr] = R[rr][c] * s[c];
        r.m[12] = t[0]; r.m[13] = t[1]; r.m[14] = t[2];
        return r;
    }

    bool node(int ni, const M4& parent, int depth, int parentIdx) {
        const Json* nodes = root_.get("nodes");
        const Json* n = nodes->at(size_t(ni < 0 ? 1000000 : ni));
        if (!n || depth > 32) return fail("node index out of range or tree too deep");
        if (++nodesVisited > 100000) return fail("too many nodes");
        const M4 w = mul(parent, local(*n));
        Scene::nodes[size_t(ni)].parent = parentIdx;
        order.push_back(ni);
        if (const Json* mi = n->get("mesh")) if (mi->isNum()) if (!mesh(int(mi->num), w, ni)) return false;
        if (const Json* ch = n->get("children"))
            for (const auto& c : ch->a) if (c.isNum() && !node(int(c.num), w, depth + 1, ni)) return false;
        return true;
    }

    bool mesh(int mi, const M4& w, int nodeIdx) {
        const Json* meshes = root_.get("meshes");
        const Json* m = meshes ? meshes->at(size_t(mi < 0 ? 1000000 : mi)) : nullptr;
        if (!m) return fail("mesh index out of range");
        const Json* prims = m->get("primitives");
        if (!prims) return true;
        for (const auto& pr : prims->a) {
            const Json* mode = pr.get("mode");
            if (mode && mode->isNum() && int(mode->num) != 4) continue;   // triangles only
            const Json* at = pr.get("attributes");
            const Json* pos = at ? at->get("POSITION") : nullptr;
            if (!pos || !pos->isNum()) continue;
            Accessor ap;
            if (!accessor(int(pos->num), ap, 3)) return false;
            if (ap.comp != 5126) return fail("POSITION is not float");
            Accessor an, au;
            bool haveUv = false;
            if (const Json* tt = at->get("TEXCOORD_0")) if (tt->isNum()) {
                if (!accessor(int(tt->num), au, 2, true)) return false;
                if (au.count != ap.count || au.comp == 5125 || (au.norm == false && au.comp != 5126)) return fail("TEXCOORD_0 has another count or format");
                haveUv = true;
            }
            bool haveN = false;
            if (const Json* nn = at->get("NORMAL")) if (nn->isNum()) {
                if (!accessor(int(nn->num), an, 3)) return false;
                if (an.comp != 5126 || an.count != ap.count) return fail("NORMAL is not float or has another count");
                haveN = true;
            }
            const size_t base = verts.size();
            if (base + ap.count > 4000000) return fail("too many vertices");
            for (size_t i = 0; i < ap.count; ++i) {
                const double x = comp(ap, i, 0), y = comp(ap, i, 1), z = comp(ap, i, 2);
                Vertex v{};
                v.p[0] = float(x);
                v.p[1] = float(y);
                v.p[2] = float(z);
                const double wx = w.m[0] * x + w.m[4] * y + w.m[8] * z + w.m[12], wy = w.m[1] * x + w.m[5] * y + w.m[9] * z + w.m[13],
                             wz = w.m[2] * x + w.m[6] * y + w.m[10] * z + w.m[14];
                const double wp[3] = {wx, wy, wz};
                for (int k = 0; k < 3; ++k) { bmin[k] = std::fmin(bmin[k], float(wp[k])); bmax[k] = std::fmax(bmax[k], float(wp[k])); }
                if (haveUv) {
                    const double sc = au.norm ? (au.comp == 5123 ? 1.0 / 65535.0 : 1.0 / 255.0) : 1.0;
                    v.uv[0] = float(comp(au, i, 0) * sc);
                    v.uv[1] = float(comp(au, i, 1) * sc);
                }
                if (haveN) {
                    const double nx = comp(an, i, 0), ny = comp(an, i, 1), nz = comp(an, i, 2);
                    double r[3] = {nx, ny, nz};
                    const double l = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
                    if (l > 1e-12) for (int k = 0; k < 3; ++k) v.n[k] = float(r[k] / l);
                    else v.n[1] = 1.0f;
                }
                verts.push_back(v);
            }
            const size_t firstIdx = idx.size();
            int matIdx = -1;
            if (const Json* mm = pr.get("material")) if (mm->isNum() && mm->num >= 0 && size_t(mm->num) < Scene::mats.size()) matIdx = int(mm->num);
            if (const Json* ii = pr.get("indices")) {
                Accessor ai;
                if (!ii->isNum()) return fail("bad indices accessor");
                if (!accessor(int(ii->num), ai, 1)) return false;
                if (ai.comp == 5126) return fail("indices are float");
                for (size_t i = 0; i + 3 <= ai.count; i += 3) {
                    uint32_t t[3];
                    for (int k = 0; k < 3; ++k) {
                        t[k] = uint32_t(comp(ai, i + size_t(k), 0));
                        if (t[k] >= ap.count) return fail("index out of range");
                    }
                    for (int k = 0; k < 3; ++k) idx.push_back(uint32_t(base) + t[k]);
                }
            } else {
                for (size_t i = 0; i + 3 <= ap.count; ++i) idx.push_back(uint32_t(base + i));
            }
            if (!haveN) {   // smooth normals from the faces
                for (size_t i = firstIdx; i + 3 <= idx.size(); i += 3) {
                    const Vertex &a = verts[idx[i]], &b = verts[idx[i + 1]], &c = verts[idx[i + 2]];
                    const double u[3] = {double(b.p[0]) - a.p[0], double(b.p[1]) - a.p[1], double(b.p[2]) - a.p[2]};
                    const double v[3] = {double(c.p[0]) - a.p[0], double(c.p[1]) - a.p[1], double(c.p[2]) - a.p[2]};
                    const double f[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
                    for (int k = 0; k < 3; ++k) {
                        Vertex& t = verts[idx[i + size_t(k)]];
                        for (int j = 0; j < 3; ++j) t.n[j] += float(f[j]);
                    }
                }
                for (size_t i = base; i < verts.size(); ++i) {
                    Vertex& t = verts[i];
                    const double l = std::sqrt(double(t.n[0]) * t.n[0] + double(t.n[1]) * t.n[1] + double(t.n[2]) * t.n[2]);
                    if (l > 1e-12) for (int j = 0; j < 3; ++j) t.n[j] = float(t.n[j] / l);
                    else t.n[1] = 1.0f;
                }
            }
            if (idx.size() > firstIdx) Scene::prims.push_back(Prim{uint32_t(firstIdx), uint32_t(idx.size() - firstIdx), matIdx, nodeIdx});
            ++primitives;
        }
        return true;
    }
};

}  // namespace ctglb
