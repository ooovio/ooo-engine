#include "ooovio/rdg.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ooovio {

namespace {

const char* ResourceKindName(ERDGResourceKind kind) {
    switch (kind) {
        case ERDGResourceKind::Texture2D:    return "Texture2D";
        case ERDGResourceKind::Buffer:       return "Buffer";
        case ERDGResourceKind::RenderTarget: return "RenderTarget";
        case ERDGResourceKind::DepthStencil: return "DepthStencil";
        default:                             return "Unknown";
    }
}

std::string JsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

} // namespace

FRDGResourceHandle FRDGBuilder::RegisterResource(const std::string& name,
                                                 ERDGResourceKind kind,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 uint32_t bytes) {
    FRDGResourceDesc desc;
    desc.name = name;
    desc.kind = kind;
    desc.width = width;
    desc.height = height;
    desc.bytes = bytes;
    return RegisterResource(desc);
}

FRDGResourceHandle FRDGBuilder::RegisterResource(const FRDGResourceDesc& desc) {
    FRDGResourceHandle handle{Uuid7::New()};
    resources_.push_back({handle, desc});
    return handle;
}

Uuid7 FRDGBuilder::AddPass(const FRDGPassDesc& desc) {
    FRDGPassDesc copy = desc;
    if (copy.pass_id.IsNil()) {
        copy.pass_id = Uuid7::New();
    }
    Uuid7 id = copy.pass_id;
    passes_.push_back(std::move(copy));
    return id;
}

Uuid7 FRDGBuilder::AddPass(const std::string& name,
                           std::vector<FRDGResourceHandle> reads,
                           std::vector<FRDGResourceHandle> writes,
                           std::function<void()> execute) {
    FRDGPassDesc desc;
    desc.pass_id = Uuid7::New();
    desc.name = name;
    desc.reads = std::move(reads);
    desc.writes = std::move(writes);
    desc.execute = std::move(execute);
    return AddPass(desc);
}

void FRDGBuilder::Reset() {
    resources_.clear();
    passes_.clear();
    last_edges_.clear();
    timings_.clear();
    execution_order_.clear();
    total_us_ = 0.0;
    last_error_.clear();
}

bool FRDGBuilder::Execute() {
    last_edges_.clear();
    timings_.clear();
    execution_order_.clear();
    total_us_ = 0.0;
    last_error_.clear();

    std::unordered_set<Uuid7> valid_resources;
    valid_resources.reserve(resources_.size());
    for (const auto& r : resources_) {
        valid_resources.insert(r.handle.id);
    }

    const size_t n = passes_.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p = passes_[i];
        for (const auto& rh : p.reads) {
            if (!rh.IsValid() || valid_resources.find(rh.id) == valid_resources.end()) {
                last_error_ = "Pass '" + p.name + "' reads unregistered RDG resource " + rh.id.ToString();
                return false;
            }
        }
        for (const auto& wh : p.writes) {
            if (!wh.IsValid() || valid_resources.find(wh.id) == valid_resources.end()) {
                last_error_ = "Pass '" + p.name + "' writes unregistered RDG resource " + wh.id.ToString();
                return false;
            }
        }
    }

    // Build dependency edges per resource (supporting both declaration order and out-of-order pass registration).
    std::vector<std::vector<size_t>> adj(n);
    std::vector<size_t> indegree(n, 0);
    std::unordered_set<uint64_t> edge_dedup;

    auto add_edge = [&](size_t u, size_t v, const FRDGResourceHandle& res) {
        if (u == v) return;
        uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
        if (edge_dedup.insert(key).second) {
            adj[u].push_back(v);
            indegree[v]++;
            last_edges_.push_back({u, v, res});
        }
    };

    for (const auto& res_entry : resources_) {
        const FRDGResourceHandle& res = res_entry.handle;
        std::vector<size_t> pure_writers;
        std::vector<size_t> read_writers;
        std::vector<size_t> pure_readers;

        for (size_t i = 0; i < n; ++i) {
            bool reads = std::find(passes_[i].reads.begin(), passes_[i].reads.end(), res) != passes_[i].reads.end();
            bool writes = std::find(passes_[i].writes.begin(), passes_[i].writes.end(), res) != passes_[i].writes.end();
            if (reads && writes) {
                read_writers.push_back(i);
            } else if (writes) {
                pure_writers.push_back(i);
            } else if (reads) {
                pure_readers.push_back(i);
            }
        }

        // Combine all writers in logical order: pure writers first (in registration order), then read-writers (in registration order)
        std::vector<size_t> all_writers;
        all_writers.reserve(pure_writers.size() + read_writers.size());
        for (size_t w : pure_writers) all_writers.push_back(w);
        for (size_t rw : read_writers) all_writers.push_back(rw);

        // Chain consecutive writers on the same resource (WAW / RMW serialization)
        for (size_t k = 1; k < all_writers.size(); ++k) {
            add_edge(all_writers[k - 1], all_writers[k], res);
        }

        // Connect pure readers to their producer writer(s)
        if (!all_writers.empty()) {
            for (size_t r : pure_readers) {
                // Find the most recent writer registered before r; if none (out-of-order registration), depend on the last writer.
                size_t producer = all_writers.back();
                bool found_prior = false;
                size_t next_writer = n;

                for (size_t w : all_writers) {
                    if (w < r) {
                        producer = w;
                        found_prior = true;
                    } else if (found_prior && w > r && next_writer == n) {
                        next_writer = w;
                    }
                }
                add_edge(producer, r, res);
                if (next_writer < n) {
                    add_edge(r, next_writer, res); // WAR barrier before resource overwrite
                }
            }
        }
    }

    // Kahn's topological sort with deterministic min-index priority queue
    std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
    for (size_t i = 0; i < n; ++i) {
        if (indegree[i] == 0) ready.push(i);
    }

    std::vector<size_t> order;
    order.reserve(n);
    while (!ready.empty()) {
        size_t u = ready.top();
        ready.pop();
        order.push_back(u);
        for (size_t v : adj[u]) {
            if (--indegree[v] == 0) {
                ready.push(v);
            }
        }
    }

    if (order.size() != n) {
        last_error_ = "Cycle detected in RDG pass dependency graph";
        return false;
    }

    // Execute passes in topological order and collect microsecond timings
    timings_.reserve(n);
    execution_order_.reserve(n);
    for (size_t idx : order) {
        const auto& pass = passes_[idx];
        auto t0 = std::chrono::steady_clock::now();
        if (pass.execute) {
            pass.execute();
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (us < 0.0) us = 0.0;
        timings_.push_back({pass.pass_id, pass.name, us});
        execution_order_.push_back(pass.name);
        total_us_ += us;
    }

    return true;
}

std::string FRDGBuilder::DumpGraphJson() const {
    std::ostringstream os;
    os << "{\n";
    os << "  \"resources\": [\n";
    for (size_t i = 0; i < resources_.size(); ++i) {
        const auto& r = resources_[i];
        os << "    {\"id\":\"" << r.handle.id.ToString()
           << "\",\"name\":\"" << JsonEscape(r.desc.name)
           << "\",\"kind\":\"" << ResourceKindName(r.desc.kind)
           << "\",\"width\":" << r.desc.width
           << ",\"height\":" << r.desc.height
           << ",\"bytes\":" << r.desc.bytes << "}";
        if (i + 1 < resources_.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n";

    os << "  \"passes\": [\n";
    for (size_t i = 0; i < passes_.size(); ++i) {
        const auto& p = passes_[i];
        os << "    {\"id\":\"" << p.pass_id.ToString()
           << "\",\"name\":\"" << JsonEscape(p.name) << "\",\"reads\":[";
        for (size_t j = 0; j < p.reads.size(); ++j) {
            os << "\"" << p.reads[j].id.ToString() << "\"";
            if (j + 1 < p.reads.size()) os << ",";
        }
        os << "],\"writes\":[";
        for (size_t j = 0; j < p.writes.size(); ++j) {
            os << "\"" << p.writes[j].id.ToString() << "\"";
            if (j + 1 < p.writes.size()) os << ",";
        }
        os << "]}";
        if (i + 1 < passes_.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n";

    os << "  \"edges\": [\n";
    for (size_t i = 0; i < last_edges_.size(); ++i) {
        const auto& e = last_edges_[i];
        os << "    {\"from\":\"" << JsonEscape(passes_[e.from_pass].name)
           << "\",\"to\":\"" << JsonEscape(passes_[e.to_pass].name)
           << "\",\"resource_id\":\"" << e.resource.id.ToString() << "\"}";
        if (i + 1 < last_edges_.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n";

    os << "  \"execution_order\": [";
    for (size_t i = 0; i < execution_order_.size(); ++i) {
        os << "\"" << JsonEscape(execution_order_[i]) << "\"";
        if (i + 1 < execution_order_.size()) os << ",";
    }
    os << "],\n";

    os << "  \"timings_us\": [\n";
    for (size_t i = 0; i < timings_.size(); ++i) {
        char num_buf[64];
        std::snprintf(num_buf, sizeof(num_buf), "%.3f", timings_[i].microseconds);
        os << "    {\"id\":\"" << timings_[i].pass_id.ToString()
           << "\",\"name\":\"" << JsonEscape(timings_[i].name)
           << "\",\"us\":" << num_buf << "}";
        if (i + 1 < timings_.size()) os << ",";
        os << "\n";
    }
    os << "  ],\n";

    char total_buf[64];
    std::snprintf(total_buf, sizeof(total_buf), "%.3f", total_us_);
    os << "  \"total_us\": " << total_buf << "\n";
    os << "}\n";
    return os.str();
}

} // namespace ooovio
