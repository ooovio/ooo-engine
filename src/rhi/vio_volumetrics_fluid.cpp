#include "ooo/vio_volumetrics_fluid.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ooo {

namespace {

constexpr float kTwoPiF = 6.28318530717958647692f;

uint32_t HashU32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float Hash3f(int ix, int iy, int iz, uint32_t seed) {
    uint32_t h = HashU32(static_cast<uint32_t>(ix) * 374761393u ^
                         static_cast<uint32_t>(iy) * 668265263u ^
                         static_cast<uint32_t>(iz) * 2147483647u ^ seed);
    return static_cast<float>(h & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

float ValueNoise3DTileable(float x, float y, float z, int period, uint32_t seed) {
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const float fz = std::floor(z);
    const float tx = x - fx;
    const float ty = y - fy;
    const float tz = z - fz;
    const float ux = tx * tx * (3.0f - 2.0f * tx);
    const float uy = ty * ty * (3.0f - 2.0f * ty);
    const float uz = tz * tz * (3.0f - 2.0f * tz);

    auto wrap = [period](int v) -> int {
        int m = v % period;
        return m < 0 ? m + period : m;
    };
    const int x0 = wrap(static_cast<int>(fx));
    const int y0 = wrap(static_cast<int>(fy));
    const int z0 = wrap(static_cast<int>(fz));
    const int x1 = wrap(x0 + 1);
    const int y1 = wrap(y0 + 1);
    const int z1 = wrap(z0 + 1);

    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = Hash3f(x0, y0, z0, seed);
    const float c100 = Hash3f(x1, y0, z0, seed);
    const float c010 = Hash3f(x0, y1, z0, seed);
    const float c110 = Hash3f(x1, y1, z0, seed);
    const float c001 = Hash3f(x0, y0, z1, seed);
    const float c101 = Hash3f(x1, y0, z1, seed);
    const float c011 = Hash3f(x0, y1, z1, seed);
    const float c111 = Hash3f(x1, y1, z1, seed);

    const float c00 = lerp(c000, c100, ux);
    const float c10 = lerp(c010, c110, ux);
    const float c01 = lerp(c001, c101, ux);
    const float c11 = lerp(c011, c111, ux);
    return lerp(lerp(c00, c10, uy), lerp(c01, c11, uy), uz);
}

float WorleyNoise3DTileable(float x, float y, float z, int period, uint32_t seed) {
    const int cx = static_cast<int>(std::floor(x));
    const int cy = static_cast<int>(std::floor(y));
    const int cz = static_cast<int>(std::floor(z));
    auto wrap = [period](int v) -> int {
        int m = v % period;
        return m < 0 ? m + period : m;
    };
    float min_d2 = 1e9f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int gx = wrap(cx + dx);
                const int gy = wrap(cy + dy);
                const int gz = wrap(cz + dz);
                const float px = static_cast<float>(cx + dx) + Hash3f(gx, gy, gz, seed + 17u);
                const float py = static_cast<float>(cy + dy) + Hash3f(gx, gy, gz, seed + 53u);
                const float pz = static_cast<float>(cz + dz) + Hash3f(gx, gy, gz, seed + 97u);
                const float ddx = px - x;
                const float ddy = py - y;
                const float ddz = pz - z;
                min_d2 = std::min(min_d2, ddx * ddx + ddy * ddy + ddz * ddz);
            }
        }
    }
    return std::clamp(1.0f - std::sqrt(min_d2), 0.0f, 1.0f);
}

} // namespace

// ============================================================================
// FVioFluidSim3D — 3D Eulerian Navier-Stokes Smoke & Fire Solver
// ============================================================================
FVioFluidSim3D::FVioFluidSim3D(const FVioFluidSim3DConfig& cfg)
    : sim_id_(Uuid7::New()), cfg_(cfg) {
    cfg_.nx = std::clamp(cfg_.nx, 8, 96);
    cfg_.ny = std::clamp(cfg_.ny, 8, 96);
    cfg_.nz = std::clamp(cfg_.nz, 8, 128);
    Reset();
}

size_t FVioFluidSim3D::Idx(int x, int y, int z) const {
    x = std::clamp(x, 0, cfg_.nx - 1);
    y = std::clamp(y, 0, cfg_.ny - 1);
    z = std::clamp(z, 0, cfg_.nz - 1);
    return (static_cast<size_t>(z) * static_cast<size_t>(cfg_.ny) + static_cast<size_t>(y)) *
               static_cast<size_t>(cfg_.nx) +
           static_cast<size_t>(x);
}

void FVioFluidSim3D::Reset() {
    const size_t n = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz);
    vx_.assign(n, 0.0f); vy_.assign(n, 0.0f); vz_.assign(n, 0.0f);
    vx_tmp_.assign(n, 0.0f); vy_tmp_.assign(n, 0.0f); vz_tmp_.assign(n, 0.0f);
    density_.assign(n, 0.0f); density_tmp_.assign(n, 0.0f);
    temp_.assign(n, 0.0f); temp_tmp_.assign(n, 0.0f);
    fuel_.assign(n, 0.0f); fuel_tmp_.assign(n, 0.0f);
    div_.assign(n, 0.0f);
    pressure_.assign(n, 0.0f); pressure_tmp_.assign(n, 0.0f);
    curl_x_.assign(n, 0.0f); curl_y_.assign(n, 0.0f); curl_z_.assign(n, 0.0f); curl_mag_.assign(n, 0.0f);
    stats_ = {};
}

void FVioFluidSim3D::InjectSphere(float cx, float cy, float cz, float radius_norm,
                                  float density_add, float temp_add, float fuel_add,
                                  float vx, float vy, float vz) {
    const float r2 = std::max(1e-5f, radius_norm * radius_norm);
    for (int z = 1; z < cfg_.nz - 1; ++z) {
        const float fz = (static_cast<float>(z) + 0.5f) / static_cast<float>(cfg_.nz) - cz;
        for (int y = 1; y < cfg_.ny - 1; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(cfg_.ny) - cy;
            for (int x = 1; x < cfg_.nx - 1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(cfg_.nx) - cx;
                const float d2 = fx * fx + fy * fy + fz * fz;
                if (d2 < r2) {
                    const float w = 1.0f - std::sqrt(d2 / r2);
                    const size_t i = Idx(x, y, z);
                    density_[i] = std::min(4.0f, density_[i] + density_add * w);
                    temp_[i] = std::min(5.0f, temp_[i] + temp_add * w);
                    fuel_[i] = std::min(3.0f, fuel_[i] + fuel_add * w);
                    vx_[i] += vx * w;
                    vy_[i] += vy * w;
                    vz_[i] += vz * w;
                }
            }
        }
    }
}

void FVioFluidSim3D::InjectExplosion(float cx, float cy, float cz, float radius_norm,
                                     float blast_speed, float temp_add,
                                     float fuel_add, float soot_add) {
    const float r = std::max(1e-3f, radius_norm);
    const float r2 = r * r;
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const float inv_nx = 1.0f / static_cast<float>(nx);
    const float inv_ny = 1.0f / static_cast<float>(ny);
    const float inv_nz = 1.0f / static_cast<float>(nz);
    for (int z = 1; z < nz - 1; ++z) {
        const float fz = (static_cast<float>(z) + 0.5f) * inv_nz - cz;
        for (int y = 1; y < ny - 1; ++y) {
            const float fy = (static_cast<float>(y) + 0.5f) * inv_ny - cy;
            for (int x = 1; x < nx - 1; ++x) {
                const float fx = (static_cast<float>(x) + 0.5f) * inv_nx - cx;
                const float d2 = fx * fx + fy * fy + fz * fz;
                if (d2 >= r2) continue;
                const float dist = std::sqrt(d2);
                const float u = dist / r;
                const float core_w = 1.0f - u;
                const float shell_w = std::max(0.0f, 1.0f - std::fabs(u - 0.55f) * 2.2f);
                const size_t i = Idx(x, y, z);
                density_[i] = std::min(4.0f, density_[i] + soot_add * (0.45f * core_w + 0.85f * shell_w));
                temp_[i] = std::min(5.0f, temp_[i] + temp_add * core_w * core_w);
                fuel_[i] = std::min(3.0f, fuel_[i] + fuel_add * core_w);
                if (dist > 1e-5f) {
                    const float inv_d = 1.0f / dist;
                    const float v_mag = blast_speed * (1.0f - u * u);
                    vx_[i] += fx * inv_d * v_mag;
                    vy_[i] += fy * inv_d * v_mag;
                    vz_[i] += fz * inv_d * v_mag;
                } else {
                    vz_[i] += blast_speed * 0.5f;
                }
            }
        }
    }
}

float FVioFluidSim3D::SampleTrilinear(const std::vector<float>& field, float x, float y, float z) const {
    x = std::clamp(x, 0.5f, static_cast<float>(cfg_.nx) - 1.5001f);
    y = std::clamp(y, 0.5f, static_cast<float>(cfg_.ny) - 1.5001f);
    z = std::clamp(z, 0.5f, static_cast<float>(cfg_.nz) - 1.5001f);
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int z0 = static_cast<int>(std::floor(z));
    const float sx = x - static_cast<float>(x0);
    const float sy = y - static_cast<float>(y0);
    const float sz = z - static_cast<float>(z0);

    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
    const float c000 = field[Idx(x0, y0, z0)];
    const float c100 = field[Idx(x0 + 1, y0, z0)];
    const float c010 = field[Idx(x0, y0 + 1, z0)];
    const float c110 = field[Idx(x0 + 1, y0 + 1, z0)];
    const float c001 = field[Idx(x0, y0, z0 + 1)];
    const float c101 = field[Idx(x0 + 1, y0, z0 + 1)];
    const float c011 = field[Idx(x0, y0 + 1, z0 + 1)];
    const float c111 = field[Idx(x0 + 1, y0 + 1, z0 + 1)];
    return lerp(lerp(lerp(c000, c100, sx), lerp(c010, c110, sx), sy),
                lerp(lerp(c001, c101, sx), lerp(c011, c111, sx), sy), sz);
}

void FVioFluidSim3D::Step(float dt) {
    dt = std::clamp(dt, 1e-4f, 0.05f);
    const int nx = cfg_.nx, ny = cfg_.ny, nz = cfg_.nz;
    const size_t sx = 1u;
    const size_t sy = static_cast<size_t>(nx);
    const size_t sz = static_cast<size_t>(nx) * static_cast<size_t>(ny);
    const float max_fx = static_cast<float>(nx) - 1.5001f;
    const float max_fy = static_cast<float>(ny) - 1.5001f;
    const float max_fz = static_cast<float>(nz) - 1.5001f;

    // 1. Fuel combustion + thermal buoyancy + smoke gravity (direct stride indexing)
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                if (fuel_[i] > 0.01f && temp_[i] > 0.15f) {
                    const float burned = std::min(fuel_[i], fuel_[i] * cfg_.fuel_burn_rate * dt);
                    fuel_[i] -= burned;
                    temp_[i] = std::min(5.0f, temp_[i] + burned * 4.5f);
                    density_[i] = std::min(4.0f, density_[i] + burned * 0.9f);
                }
                vz_[i] += (cfg_.buoyancy * temp_[i] - cfg_.gravity_smoke * density_[i]) * dt;
            }
        }
    }

    // 2. Curl vorticity confinement (preserves sharp turbulent billowing eddies, direct stride indexing)
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float dw_dy = 0.5f * (vz_[i + sy] - vz_[i - sy]);
                const float dv_dz = 0.5f * (vy_[i + sz] - vy_[i - sz]);
                const float du_dz = 0.5f * (vx_[i + sz] - vx_[i - sz]);
                const float dw_dx = 0.5f * (vz_[i + sx] - vz_[i - sx]);
                const float dv_dx = 0.5f * (vy_[i + sx] - vy_[i - sx]);
                const float du_dy = 0.5f * (vx_[i + sy] - vx_[i - sy]);
                const float cx = dw_dy - dv_dz;
                const float cy = du_dz - dw_dx;
                const float cz = dv_dx - du_dy;
                curl_x_[i] = cx;
                curl_y_[i] = cy;
                curl_z_[i] = cz;
                curl_mag_[i] = std::sqrt(cx * cx + cy * cy + cz * cz);
            }
        }
    }
    const float vort_dt = cfg_.vorticity_strength * dt;
    for (int z = 2; z < nz - 2; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 2; y < ny - 2; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 2; x < nx - 2; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                float gx = 0.5f * (curl_mag_[i + sx] - curl_mag_[i - sx]);
                float gy = 0.5f * (curl_mag_[i + sy] - curl_mag_[i - sy]);
                float gz = 0.5f * (curl_mag_[i + sz] - curl_mag_[i - sz]);
                const float inv_len = 1.0f / (std::sqrt(gx * gx + gy * gy + gz * gz) + 1e-5f);
                gx *= inv_len; gy *= inv_len; gz *= inv_len;
                const float cx = curl_x_[i], cy = curl_y_[i], cz = curl_z_[i];
                vx_[i] += (gy * cz - gz * cy) * vort_dt;
                vy_[i] += (gz * cx - gx * cz) * vort_dt;
                vz_[i] += (gx * cy - gy * cx) * vort_dt;
            }
        }
    }

    // 3. True 2nd-Order RK2 Midpoint + Bounded BFECC (Kim et al. 2005) Advection using existing curl scratch buffers!
    // Zero extra heap allocations, exact zero error on integer shifts, symmetric, and monotonically clamped to 8-corner min/max.
    const float vel_scale = dt * 10.0f;
    auto evalTrilinearWeights = [&](float px, float py, float pz, size_t& base,
                                    float& w000, float& w100, float& w010, float& w110,
                                    float& w001, float& w101, float& w011, float& w111) {
        px = std::clamp(px, 0.5f, max_fx);
        py = std::clamp(py, 0.5f, max_fy);
        pz = std::clamp(pz, 0.5f, max_fz);
        const int x0 = static_cast<int>(px);
        const int y0 = static_cast<int>(py);
        const int z0 = static_cast<int>(pz);
        const float tx = px - static_cast<float>(x0);
        const float ty = py - static_cast<float>(y0);
        const float tz = pz - static_cast<float>(z0);
        const float ix = 1.0f - tx, iy = 1.0f - ty, iz = 1.0f - tz;
        base = static_cast<size_t>(z0) * sz + static_cast<size_t>(y0) * sy + static_cast<size_t>(x0);
        w000 = ix * iy * iz; w100 = tx * iy * iz; w010 = ix * ty * iz; w110 = tx * ty * iz;
        w001 = ix * iy * tz; w101 = tx * iy * tz; w011 = ix * ty * tz; w111 = tx * ty * tz;
    };
    auto dot8 = [&](const std::vector<float>& f, size_t b,
                    float w000, float w100, float w010, float w110,
                    float w001, float w101, float w011, float w111) -> float {
        return f[b] * w000 + f[b + sx] * w100 + f[b + sy] * w010 + f[b + sy + sx] * w110 +
               f[b + sz] * w001 + f[b + sz + sx] * w101 + f[b + sz + sy] * w011 + f[b + sz + sy + sx] * w111;
    };
    auto minmax8 = [&](const std::vector<float>& f, size_t b, float& out_min, float& out_max) {
        const float c000 = f[b], c100 = f[b + sx], c010 = f[b + sy], c110 = f[b + sy + sx];
        const float c001 = f[b + sz], c101 = f[b + sz + sx], c011 = f[b + sz + sy], c111 = f[b + sz + sy + sx];
        out_min = std::min({c000, c100, c010, c110, c001, c101, c011, c111});
        out_max = std::max({c000, c100, c010, c110, c001, c101, c011, c111});
    };

    // Pass 3a: Forward RK2 midpoint advection of velocity, fuel, and raw phi_hat (into curl_x_/curl_y_)
    std::fill(curl_x_.begin(), curl_x_.end(), 0.0f);
    std::fill(curl_y_.begin(), curl_y_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float fx = static_cast<float>(x);
                const float fy = static_cast<float>(y);
                const float fz = static_cast<float>(z);

                size_t mb = 0;
                float mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111;
                evalTrilinearWeights(fx - vx_[i] * (0.5f * vel_scale),
                                     fy - vy_[i] * (0.5f * vel_scale),
                                     fz - vz_[i] * (0.5f * vel_scale),
                                     mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvx = dot8(vx_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvy = dot8(vy_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvz = dot8(vz_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);

                size_t b = 0;
                float w000, w100, w010, w110, w001, w101, w011, w111;
                evalTrilinearWeights(fx - mvx * vel_scale, fy - mvy * vel_scale, fz - mvz * vel_scale,
                                     b, w000, w100, w010, w110, w001, w101, w011, w111);

                vx_tmp_[i] = dot8(vx_, b, w000, w100, w010, w110, w001, w101, w011, w111) * cfg_.velocity_dissipation;
                vy_tmp_[i] = dot8(vy_, b, w000, w100, w010, w110, w001, w101, w011, w111) * cfg_.velocity_dissipation;
                vz_tmp_[i] = dot8(vz_, b, w000, w100, w010, w110, w001, w101, w011, w111) * cfg_.velocity_dissipation;
                fuel_tmp_[i] = dot8(fuel_, b, w000, w100, w010, w110, w001, w101, w011, w111) * 0.99f;
                curl_x_[i] = dot8(density_, b, w000, w100, w010, w110, w001, w101, w011, w111);
                curl_y_[i] = dot8(temp_, b, w000, w100, w010, w110, w001, w101, w011, w111);
            }
        }
    }

    // Pass 3b: Reverse RK2 trace of phi_hat along +v to build error-compensated phi_bar in density_tmp_/temp_tmp_
    std::fill(density_tmp_.begin(), density_tmp_.end(), 0.0f);
    std::fill(temp_tmp_.begin(), temp_tmp_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float fx = static_cast<float>(x);
                const float fy = static_cast<float>(y);
                const float fz = static_cast<float>(z);

                size_t mb = 0;
                float mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111;
                evalTrilinearWeights(fx + vx_[i] * (0.5f * vel_scale),
                                     fy + vy_[i] * (0.5f * vel_scale),
                                     fz + vz_[i] * (0.5f * vel_scale),
                                     mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvx = dot8(vx_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvy = dot8(vy_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvz = dot8(vz_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);

                size_t fb = 0;
                float fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111;
                evalTrilinearWeights(fx + mvx * vel_scale, fy + mvy * vel_scale, fz + mvz * vel_scale,
                                     fb, fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111);

                const float phi_hh_d = dot8(curl_x_, fb, fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111);
                const float phi_hh_t = dot8(curl_y_, fb, fw000, fw100, fw010, fw110, fw001, fw101, fw011, fw111);
                density_tmp_[i] = density_[i] + 0.5f * (density_[i] - phi_hh_d);
                temp_tmp_[i]    = temp_[i]    + 0.5f * (temp_[i]    - phi_hh_t);
            }
        }
    }

    // Pass 3c: Advect phi_bar along -v with strict 8-corner local min/max clamping (monotone, ringing-free!)
    std::fill(curl_x_.begin(), curl_x_.end(), 0.0f);
    std::fill(curl_y_.begin(), curl_y_.end(), 0.0f);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float fx = static_cast<float>(x);
                const float fy = static_cast<float>(y);
                const float fz = static_cast<float>(z);

                size_t mb = 0;
                float mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111;
                evalTrilinearWeights(fx - vx_[i] * (0.5f * vel_scale),
                                     fy - vy_[i] * (0.5f * vel_scale),
                                     fz - vz_[i] * (0.5f * vel_scale),
                                     mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvx = dot8(vx_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvy = dot8(vy_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);
                const float mvz = dot8(vz_, mb, mw000, mw100, mw010, mw110, mw001, mw101, mw011, mw111);

                size_t b = 0;
                float w000, w100, w010, w110, w001, w101, w011, w111;
                evalTrilinearWeights(fx - mvx * vel_scale, fy - mvy * vel_scale, fz - mvz * vel_scale,
                                     b, w000, w100, w010, w110, w001, w101, w011, w111);

                float d_min, d_max, t_min, t_max;
                minmax8(density_, b, d_min, d_max);
                minmax8(temp_, b, t_min, t_max);
                const float phi_d = std::clamp(dot8(density_tmp_, b, w000, w100, w010, w110, w001, w101, w011, w111), d_min, d_max);
                const float phi_t = std::clamp(dot8(temp_tmp_, b, w000, w100, w010, w110, w001, w101, w011, w111), t_min, t_max);
                curl_x_[i] = phi_d * cfg_.density_dissipation;
                curl_y_[i] = phi_t * cfg_.temp_dissipation;
            }
        }
    }
    vx_.swap(vx_tmp_); vy_.swap(vy_tmp_); vz_.swap(vz_tmp_);
    density_.swap(curl_x_); temp_.swap(curl_y_); fuel_.swap(fuel_tmp_);

    // 4. Divergence calculation + Warm-Started Red-Black Gauss-Seidel SOR (omega=1.62) Poisson projection
    // Converges ~6x faster per iteration than cold-started Jacobi with zero pressure buffer swap!
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                div_[i] = 0.5f * ((vx_[i + sx] - vx_[i - sx]) +
                                  (vy_[i + sy] - vy_[i - sy]) +
                                  (vz_[i + sz] - vz_[i - sz]));
                // Mild warm-start decay preserves previous pressure solution while preventing drift
                pressure_[i] *= 0.85f;
            }
        }
    }
    constexpr float kSorOmega = 1.62f;
    constexpr float kSorInv6 = kSorOmega * (1.0f / 6.0f);
    constexpr float kSorKeep = 1.0f - kSorOmega;
    const int sor_iters = std::max(1, cfg_.jacobi_iterations);
    for (int it = 0; it < sor_iters; ++it) {
        for (int color = 0; color < 2; ++color) {
            for (int z = 1; z < nz - 1; ++z) {
                const size_t z_off = static_cast<size_t>(z) * sz;
                for (int y = 1; y < ny - 1; ++y) {
                    const size_t row = z_off + static_cast<size_t>(y) * sy;
                    const int x_start = 1 + ((z + y + color) & 1);
                    for (int x = x_start; x < nx - 1; x += 2) {
                        const size_t i = row + static_cast<size_t>(x);
                        const float sum_p = pressure_[i + sx] + pressure_[i - sx] +
                                            pressure_[i + sy] + pressure_[i - sy] +
                                            pressure_[i + sz] + pressure_[i - sz];
                        pressure_[i] = kSorKeep * pressure_[i] + (sum_p - div_[i]) * kSorInv6;
                    }
                }
            }
        }
    }

    // 5. Subtract pressure gradient & compute telemetry (direct stride indexing)
    float max_div = 0.0f, total_d = 0.0f, peak_t = 0.0f, max_spd = 0.0f, weighted_z = 0.0f;
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                vx_[i] -= 0.5f * (pressure_[i + sx] - pressure_[i - sx]);
                vy_[i] -= 0.5f * (pressure_[i + sy] - pressure_[i - sy]);
                vz_[i] -= 0.5f * (pressure_[i + sz] - pressure_[i - sz]);
            }
        }
    }
    const float inv_nz = 1.0f / static_cast<float>(nz);
    for (int z = 1; z < nz - 1; ++z) {
        const size_t z_off = static_cast<size_t>(z) * sz;
        const float z_norm = static_cast<float>(z) * inv_nz;
        for (int y = 1; y < ny - 1; ++y) {
            const size_t row = z_off + static_cast<size_t>(y) * sy;
            for (int x = 1; x < nx - 1; ++x) {
                const size_t i = row + static_cast<size_t>(x);
                const float d = std::fabs(0.5f * ((vx_[i + sx] - vx_[i - sx]) +
                                                  (vy_[i + sy] - vy_[i - sy]) +
                                                  (vz_[i + sz] - vz_[i - sz])));
                max_div = std::max(max_div, d);
                total_d += density_[i];
                weighted_z += density_[i] * z_norm;
                peak_t = std::max(peak_t, temp_[i]);
                max_spd = std::max(max_spd, std::sqrt(vx_[i] * vx_[i] + vy_[i] * vy_[i] + vz_[i] * vz_[i]));
            }
        }
    }
    stats_.step_count++;
    stats_.total_density = total_d;
    stats_.peak_temperature = peak_t;
    stats_.max_divergence = max_div;
    stats_.max_speed = max_spd;
    stats_.center_of_mass_z = (total_d > 1e-4f) ? (weighted_z / total_d) : 0.0f;
}

void FVioFluidSim3D::PackVolumeRGBA32F(std::vector<float>& out_rgba) const {
    const size_t n = static_cast<size_t>(cfg_.nx) * static_cast<size_t>(cfg_.ny) * static_cast<size_t>(cfg_.nz);
    out_rgba.resize(n * 4u);
    for (size_t i = 0; i < n; ++i) {
        out_rgba[i * 4 + 0] = density_[i];
        out_rgba[i * 4 + 1] = temp_[i];
        out_rgba[i * 4 + 2] = fuel_[i];
        out_rgba[i * 4 + 3] = std::sqrt(vx_[i] * vx_[i] + vy_[i] * vy_[i] + vz_[i] * vz_[i]);
    }
}

GpuFluidVolumeUniforms FVioFluidSim3D::MakeGpuUniforms(float density_scale, float fire_intensity) const {
    GpuFluidVolumeUniforms u{};
    u.bounds_min[0] = static_cast<float>(cfg_.world_min.X);
    u.bounds_min[1] = static_cast<float>(cfg_.world_min.Y);
    u.bounds_min[2] = static_cast<float>(cfg_.world_min.Z);
    u.bounds_min[3] = 1.0f; // enabled
    u.bounds_max[0] = static_cast<float>(cfg_.world_max.X);
    u.bounds_max[1] = static_cast<float>(cfg_.world_max.Y);
    u.bounds_max[2] = static_cast<float>(cfg_.world_max.Z);
    u.bounds_max[3] = density_scale;
    u.params[0] = fire_intensity;
    u.params[1] = cfg_.buoyancy;
    u.params[2] = cfg_.vorticity_strength;
    u.params[3] = static_cast<float>(cfg_.nx);
    return u;
}

// ============================================================================
// FVioOceanFftSim — Tessendorf Phillips-Spectrum 2D Radix-2 FFT Ocean
// ============================================================================
FVioOceanFftSim::FVioOceanFftSim(const FVioOceanFftConfig& cfg)
    : ocean_id_(Uuid7::New()), cfg_(cfg) {
    int n = 64;
    if (cfg_.grid_size >= 128) n = 128;
    else if (cfg_.grid_size <= 32) n = 32;
    cfg_.grid_size = n;
    InitPhillipsSpectrum();
    Step(0.0f);
}

void FVioOceanFftSim::InitPhillipsSpectrum() {
    const int N = cfg_.grid_size;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    h0_re_.assign(total, 0.0f);
    h0_im_.assign(total, 0.0f);
    h0_conj_re_.assign(total, 0.0f);
    h0_conj_im_.assign(total, 0.0f);
    omega_.assign(total, 0.0f);
    height_cm_.assign(total, 0.0f);
    disp_x_cm_.assign(total, 0.0f);
    disp_y_cm_.assign(total, 0.0f);
    grad_x_.assign(total, 0.0f);
    grad_y_.assign(total, 0.0f);
    foam_.assign(total, 0.0f);
    fft_h_re_.assign(total, 0.0f);
    fft_h_im_.assign(total, 0.0f);
    fft_dxy_re_.assign(total, 0.0f);
    fft_dxy_im_.assign(total, 0.0f);
    fft_sxy_re_.assign(total, 0.0f);
    fft_sxy_im_.assign(total, 0.0f);
    fft_col_re_.assign(static_cast<size_t>(N), 0.0f);
    fft_col_im_.assign(static_cast<size_t>(N), 0.0f);

    const float L_m = std::max(1.0f, cfg_.patch_size_cm * 0.01f);
    const float g = 9.81f;
    const float V = std::max(0.5f, cfg_.wind_speed_mps);
    const float L_wave = (V * V) / g;
    const float wlen = std::sqrt(cfg_.wind_dir_x * cfg_.wind_dir_x + cfg_.wind_dir_y * cfg_.wind_dir_y) + 1e-6f;
    const float wx = cfg_.wind_dir_x / wlen;
    const float wy = cfg_.wind_dir_y / wlen;
    const float small_l = L_m * 0.001f;

    auto phillips = [&](float kx, float ky) -> float {
        const float k2 = kx * kx + ky * ky;
        if (k2 < 1e-8f) return 0.0f;
        const float k4 = k2 * k2;
        const float k = std::sqrt(k2);
        const float k_dot_w = (kx * wx + ky * wy) / k;
        const float kw2 = k_dot_w * k_dot_w;
        const float damp = std::exp(-k2 * small_l * small_l);
        return cfg_.amplitude * (std::exp(-1.0f / (k2 * L_wave * L_wave)) / k4) * kw2 * damp;
    };

    auto gaussPair = [&](int x, int y, float& g0, float& g1) {
        const float u1 = std::max(1e-6f, Hash3f(x, y, 1, cfg_.seed));
        const float u2 = Hash3f(x, y, 2, cfg_.seed + 997u);
        const float mag = std::sqrt(-2.0f * std::log(u1));
        g0 = mag * std::cos(kTwoPiF * u2);
        g1 = mag * std::sin(kTwoPiF * u2);
    };

    for (int m = 0; m < N; ++m) {
        const float ky = kTwoPiF * static_cast<float>(m - N / 2) / L_m;
        for (int n = 0; n < N; ++n) {
            const float kx = kTwoPiF * static_cast<float>(n - N / 2) / L_m;
            const size_t i = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
            const float p = std::sqrt(std::max(0.0f, phillips(kx, ky)) * 0.5f);
            float r0 = 0.0f, r1 = 0.0f;
            gaussPair(n, m, r0, r1);
            h0_re_[i] = r0 * p;
            h0_im_[i] = r1 * p;

            const float pm = std::sqrt(std::max(0.0f, phillips(-kx, -ky)) * 0.5f);
            float rm0 = 0.0f, rm1 = 0.0f;
            gaussPair((N - n) % N, (N - m) % N, rm0, rm1);
            h0_conj_re_[i] = rm0 * pm;
            h0_conj_im_[i] = -rm1 * pm;

            omega_[i] = std::sqrt(g * std::sqrt(kx * kx + ky * ky));
        }
    }
}

void FVioOceanFftSim::Fft1DInPlace(float* re, float* im, size_t n, bool inverse) {
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const float sign = inverse ? 1.0f : -1.0f;
    for (size_t len = 2; len <= n; len <<= 1) {
        const float ang = sign * kTwoPiF / static_cast<float>(len);
        const float wlen_re = std::cos(ang);
        const float wlen_im = std::sin(ang);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (size_t j = 0; j < half; ++j) {
                const size_t u = i + j;
                const size_t v = u + half;
                const float vr = re[v] * w_re - im[v] * w_im;
                const float vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const float next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
    }
}

void FVioOceanFftSim::Fft1D(std::vector<float>& re, std::vector<float>& im, bool inverse) {
    Fft1DInPlace(re.data(), im.data(), re.size(), inverse);
}

void FVioOceanFftSim::Fft2D(int n, std::vector<float>& re, std::vector<float>& im, bool inverse,
                            std::vector<float>& col_re, std::vector<float>& col_im) {
    const size_t nu = static_cast<size_t>(n);
    // In-place row FFTs (zero copy!)
    for (int y = 0; y < n; ++y) {
        const size_t off = static_cast<size_t>(y) * nu;
        Fft1DInPlace(re.data() + off, im.data() + off, nu, inverse);
    }
    // Column FFTs using pre-allocated scratch buffers (zero heap allocation!)
    col_re.resize(nu);
    col_im.resize(nu);
    for (int x = 0; x < n; ++x) {
        for (int y = 0; y < n; ++y) {
            const size_t idx = static_cast<size_t>(y) * nu + static_cast<size_t>(x);
            col_re[static_cast<size_t>(y)] = re[idx];
            col_im[static_cast<size_t>(y)] = im[idx];
        }
        Fft1DInPlace(col_re.data(), col_im.data(), nu, inverse);
        for (int y = 0; y < n; ++y) {
            const size_t idx = static_cast<size_t>(y) * nu + static_cast<size_t>(x);
            re[idx] = col_re[static_cast<size_t>(y)];
            im[idx] = col_im[static_cast<size_t>(y)];
        }
    }
}

void FVioOceanFftSim::Step(float time_s) {
    time_s_ = time_s;
    const int N = cfg_.grid_size;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
    const float L_m = std::max(1.0f, cfg_.patch_size_cm * 0.01f);
    const float k_scale = kTwoPiF / L_m;

    if (fft_h_re_.size() != total) {
        fft_h_re_.resize(total); fft_h_im_.resize(total);
        fft_dxy_re_.resize(total); fft_dxy_im_.resize(total);
        fft_sxy_re_.resize(total); fft_sxy_im_.resize(total);
    }

    // Complex-pair spectrum packing: pack real spatial fields (dx, dy) into dx_hat + i*dy_hat
    // and (sx, sy) into sx_hat + i*sy_hat, reducing 5x 2D FFTs to 3x 2D FFTs.
    // Zeroing the anti-Hermitian Nyquist derivative row (m==0 for ky) and col (n==0 for kx)
    // guarantees strict Hermitian symmetry (exact discrete derivative d/dx cos(pi*x) = 0, zero imaginary cross-talk!).
    for (int m = 0; m < N; ++m) {
        const float ky = (m == 0) ? 0.0f : (k_scale * static_cast<float>(m - N / 2));
        const size_t row = static_cast<size_t>(m) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            const float kx = (n == 0) ? 0.0f : (k_scale * static_cast<float>(n - N / 2));
            const size_t i = row + static_cast<size_t>(n);
            const float wt = omega_[i] * time_s;
            const float c = std::cos(wt);
            const float s = std::sin(wt);
            // h(k,t) = h0(k) * e^{i*w*t} + h0*(-k) * e^{-i*w*t}
            const float hr = (h0_re_[i] * c - h0_im_[i] * s) + (h0_conj_re_[i] * c + h0_conj_im_[i] * s);
            const float hi = (h0_re_[i] * s + h0_im_[i] * c) + (-h0_conj_re_[i] * s + h0_conj_im_[i] * c);
            fft_h_re_[i] = hr;
            fft_h_im_[i] = hi;

            const float k2 = kx * kx + ky * ky;
            if (k2 > 1e-12f) {
                const float inv_k = 1.0f / std::sqrt(k2);
                const float nx_k = kx * inv_k;
                const float ny_k = ky * inv_k;
                // dx_hat = (hi*nx, -hr*nx), dy_hat = (hi*ny, -hr*ny) -> dx_hat + i*dy_hat = (hi*nx + hr*ny, -hr*nx + hi*ny)
                fft_dxy_re_[i] = hi * nx_k + hr * ny_k;
                fft_dxy_im_[i] = -hr * nx_k + hi * ny_k;
            } else {
                fft_dxy_re_[i] = 0.0f;
                fft_dxy_im_[i] = 0.0f;
            }
            // sx_hat = (-hi*kx, hr*kx), sy_hat = (-hi*ky, hr*ky) -> sx_hat + i*sy_hat = (-hi*kx - hr*ky, hr*kx - hi*ky)
            fft_sxy_re_[i] = -hi * kx - hr * ky;
            fft_sxy_im_[i] = hr * kx - hi * ky;
        }
    }

    Fft2D(N, fft_h_re_, fft_h_im_, true, fft_col_re_, fft_col_im_);
    Fft2D(N, fft_dxy_re_, fft_dxy_im_, true, fft_col_re_, fft_col_im_);
    Fft2D(N, fft_sxy_re_, fft_sxy_im_, true, fft_col_re_, fft_col_im_);

    max_height_cm_ = 0.0f;
    max_foam_ = 0.0f;
    const float to_cm = 100.0f;
    const float chop_cm = cfg_.choppiness * to_cm;
    for (int y = 0; y < N; ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(N);
        for (int x = 0; x < N; ++x) {
            const size_t i = row + static_cast<size_t>(x);
            const float sign = ((x + y) & 1) ? -1.0f : 1.0f;
            height_cm_[i] = fft_h_re_[i] * sign * to_cm;
            disp_x_cm_[i] = fft_dxy_re_[i] * sign * chop_cm;
            disp_y_cm_[i] = fft_dxy_im_[i] * sign * chop_cm;
            grad_x_[i] = fft_sxy_re_[i] * sign;
            grad_y_[i] = fft_sxy_im_[i] * sign;
            max_height_cm_ = std::max(max_height_cm_, std::fabs(height_cm_[i]));
        }
    }

    // Compute Jacobian determinant J = (1 + dDx/dx)(1 + dDy/dy) - (dDx/dy)(dDy/dx) for folding whitecaps
    const float cell_cm = cfg_.patch_size_cm / static_cast<float>(N);
    const float inv_2cell = 0.5f / std::max(1.0f, cell_cm);
    for (int y = 0; y < N; ++y) {
        const int ym = (y + N - 1) % N;
        const int yp = (y + 1) % N;
        for (int x = 0; x < N; ++x) {
            const int xm = (x + N - 1) % N;
            const int xp = (x + 1) % N;
            const size_t i = static_cast<size_t>(y * N + x);
            const float jxx = 1.0f + (disp_x_cm_[static_cast<size_t>(y * N + xp)] - disp_x_cm_[static_cast<size_t>(y * N + xm)]) * inv_2cell;
            const float jyy = 1.0f + (disp_y_cm_[static_cast<size_t>(yp * N + x)] - disp_y_cm_[static_cast<size_t>(ym * N + x)]) * inv_2cell;
            const float jxy = (disp_x_cm_[static_cast<size_t>(yp * N + x)] - disp_x_cm_[static_cast<size_t>(ym * N + x)]) * inv_2cell;
            const float jyx = (disp_y_cm_[static_cast<size_t>(y * N + xp)] - disp_y_cm_[static_cast<size_t>(y * N + xm)]) * inv_2cell;
            const float J = jxx * jyy - jxy * jyx;
            const float crest_boost = std::clamp(height_cm_[i] / std::max(30.0f, max_height_cm_), 0.0f, 1.0f) * 0.45f;
            const float f = std::clamp((1.0f - J) * 1.35f + crest_boost - cfg_.foam_threshold, 0.0f, 1.0f);
            foam_[i] = f;
            max_foam_ = std::max(max_foam_, f);
        }
    }
}

FVioOceanSample FVioOceanFftSim::SampleAtWorld(double world_x_cm, double world_y_cm, double sea_level_z_cm) const {
    const int N = cfg_.grid_size;
    const double inv_patch = 1.0 / std::max(1.0, static_cast<double>(cfg_.patch_size_cm));
    double u = std::fmod(world_x_cm * inv_patch, 1.0); if (u < 0.0) u += 1.0;
    double v = std::fmod(world_y_cm * inv_patch, 1.0); if (v < 0.0) v += 1.0;
    const double gx = u * static_cast<double>(N);
    const double gy = v * static_cast<double>(N);
    const int x0 = static_cast<int>(std::floor(gx)) % N;
    const int y0 = static_cast<int>(std::floor(gy)) % N;
    const int x1 = (x0 + 1) % N;
    const int y1 = (y0 + 1) % N;
    const float fx = static_cast<float>(gx - std::floor(gx));
    const float fy = static_cast<float>(gy - std::floor(gy));

    auto bilerp = [&](const std::vector<float>& arr) -> float {
        const float a = arr[static_cast<size_t>(y0 * N + x0)] * (1.0f - fx) + arr[static_cast<size_t>(y0 * N + x1)] * fx;
        const float b = arr[static_cast<size_t>(y1 * N + x0)] * (1.0f - fx) + arr[static_cast<size_t>(y1 * N + x1)] * fx;
        return a * (1.0f - fy) + b * fy;
    };

    FVioOceanSample s{};
    s.height_cm = static_cast<float>(sea_level_z_cm) + bilerp(height_cm_);
    s.disp_x_cm = bilerp(disp_x_cm_);
    s.disp_y_cm = bilerp(disp_y_cm_);
    const float sx = bilerp(grad_x_);
    const float sy = bilerp(grad_y_);
    s.normal = FVector(-sx, -sy, 1.0).GetSafeNormal();
    s.foam = bilerp(foam_);
    return s;
}

void FVioOceanFftSim::BuildDisplacedOceanMesh(float half_extent_cm, float sea_level_z_cm, int mesh_res,
                                              std::vector<GpuVertex>& out_verts,
                                              std::vector<uint32_t>& out_indices) const {
    mesh_res = std::clamp(mesh_res, 8, 160);
    out_verts.clear();
    out_indices.clear();
    const int stride = mesh_res + 1;
    out_verts.reserve(static_cast<size_t>(stride * stride));
    out_indices.reserve(static_cast<size_t>(mesh_res * mesh_res * 6));

    for (int iy = 0; iy <= mesh_res; ++iy) {
        const float ty = static_cast<float>(iy) / static_cast<float>(mesh_res);
        const float wy = -half_extent_cm + ty * (2.0f * half_extent_cm);
        for (int ix = 0; ix <= mesh_res; ++ix) {
            const float tx = static_cast<float>(ix) / static_cast<float>(mesh_res);
            const float wx = -half_extent_cm + tx * (2.0f * half_extent_cm);
            const FVioOceanSample smp = SampleAtWorld(wx, wy, sea_level_z_cm);
            GpuVertex gv{};
            gv.pos[0] = wx + smp.disp_x_cm;
            gv.pos[1] = wy + smp.disp_y_cm;
            gv.pos[2] = smp.height_cm;
            gv.u = tx * 4.0f;
            gv.v = ty * 4.0f;
            gv.normal[0] = PackSNorm16(static_cast<float>(smp.normal.X));
            gv.normal[1] = PackSNorm16(static_cast<float>(smp.normal.Y));
            gv.normal[2] = PackSNorm16(static_cast<float>(smp.normal.Z));
            // Tint deep ocean navy -> turquoise crest -> whitecap foam in vertex colors
            const float h_norm = std::clamp((smp.height_cm - sea_level_z_cm) / std::max(40.0f, max_height_cm_) * 0.5f + 0.5f, 0.0f, 1.0f);
            const float fm = std::clamp(smp.foam, 0.0f, 1.0f);
            const float r = std::clamp((0.03f + 0.08f * h_norm) * (1.0f - fm) + 0.94f * fm, 0.0f, 1.0f);
            const float g = std::clamp((0.18f + 0.28f * h_norm) * (1.0f - fm) + 0.96f * fm, 0.0f, 1.0f);
            const float b = std::clamp((0.34f + 0.24f * h_norm) * (1.0f - fm) + 0.99f * fm, 0.0f, 1.0f);
            gv.color[0] = static_cast<uint8_t>(r * 255.0f);
            gv.color[1] = static_cast<uint8_t>(g * 255.0f);
            gv.color[2] = static_cast<uint8_t>(b * 255.0f);
            gv.color[3] = 255u;
            out_verts.push_back(gv);
        }
    }
    for (int iy = 0; iy < mesh_res; ++iy) {
        for (int ix = 0; ix < mesh_res; ++ix) {
            const uint32_t a = static_cast<uint32_t>(iy * stride + ix);
            const uint32_t b = a + 1u;
            const uint32_t c = static_cast<uint32_t>((iy + 1) * stride + ix);
            const uint32_t d = c + 1u;
            out_indices.push_back(a); out_indices.push_back(b); out_indices.push_back(d);
            out_indices.push_back(a); out_indices.push_back(d); out_indices.push_back(c);
        }
    }
}

void FVioOceanFftSim::PackSurfaceTextureRGBA8(std::vector<uint8_t>& out_rgba) const {
    const int N = cfg_.grid_size;
    out_rgba.resize(static_cast<size_t>(N * N * 4));
    for (int i = 0; i < N * N; ++i) {
        const float h01 = std::clamp(height_cm_[static_cast<size_t>(i)] / std::max(50.0f, max_height_cm_) * 0.5f + 0.5f, 0.0f, 1.0f);
        const float fm = std::clamp(foam_[static_cast<size_t>(i)], 0.0f, 1.0f);
        const float r = (0.04f + 0.07f * h01) * (1.0f - fm) + 0.96f * fm;
        const float g = (0.20f + 0.28f * h01) * (1.0f - fm) + 0.97f * fm;
        const float b = (0.36f + 0.26f * h01) * (1.0f - fm) + 0.99f * fm;
        out_rgba[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
        out_rgba[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
        out_rgba[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
        out_rgba[static_cast<size_t>(i * 4 + 3)] = 255u;
    }
}

GpuOceanComputeParams FVioOceanFftSim::MakeGpuParams() const {
    GpuOceanComputeParams p{};
    p.grid_size = static_cast<uint32_t>(cfg_.grid_size);
    p.patch_size_cm = cfg_.patch_size_cm;
    p.wind_speed_mps = cfg_.wind_speed_mps;
    p.time_s = time_s_;
    p.wind_dir[0] = cfg_.wind_dir_x;
    p.wind_dir[1] = cfg_.wind_dir_y;
    p.choppiness = cfg_.choppiness;
    p.foam_threshold = cfg_.foam_threshold;
    return p;
}

// ============================================================================
// FVioVolumetricCloudField — 3D Perlin-Worley Noise & Cloud Shadow Query
// ============================================================================
FVioVolumetricCloudField::FVioVolumetricCloudField(const FVioVolumetricCloudConfig& cfg)
    : field_id_(Uuid7::New()), cfg_(cfg) {}

void FVioVolumetricCloudField::GeneratePerlinWorleyVolume3D(int res, std::vector<float>& out_density) {
    res = std::clamp(res, 8, 64);
    out_density.resize(static_cast<size_t>(res * res * res));
    for (int z = 0; z < res; ++z) {
        const float uz = static_cast<float>(z) / static_cast<float>(res);
        for (int y = 0; y < res; ++y) {
            const float uy = static_cast<float>(y) / static_cast<float>(res);
            for (int x = 0; x < res; ++x) {
                const float ux = static_cast<float>(x) / static_cast<float>(res);
                const float p0 = ValueNoise3DTileable(ux * 4.0f, uy * 4.0f, uz * 4.0f, 4, 101u);
                const float p1 = ValueNoise3DTileable(ux * 8.0f, uy * 8.0f, uz * 8.0f, 8, 211u);
                const float perlin = p0 * 0.65f + p1 * 0.35f;
                const float w0 = WorleyNoise3DTileable(ux * 4.0f, uy * 4.0f, uz * 4.0f, 4, 307u);
                const float w1 = WorleyNoise3DTileable(ux * 8.0f, uy * 8.0f, uz * 8.0f, 8, 409u);
                const float worley = w0 * 0.70f + w1 * 0.30f;
                const float pw = std::clamp(perlin * 0.55f + worley * 0.45f, 0.0f, 1.0f);
                out_density[static_cast<size_t>((z * res + y) * res + x)] = pw;
            }
        }
    }
}

float FVioVolumetricCloudField::EvaluateCloudShadow(const FVector& world_pos_cm, const FVector& sun_dir) const {
    const FVector s = sun_dir.GetSafeNormal();
    const double sz = std::max(0.15, std::fabs(s.Z));
    const double mid_alt = 0.5 * (static_cast<double>(cfg_.base_altitude_cm) + static_cast<double>(cfg_.top_altitude_cm));
    const double t = std::max(0.0, (mid_alt - world_pos_cm.Z) / sz);
    const double px = world_pos_cm.X + s.X * t + static_cast<double>(cfg_.wind_speed_cm_s * cfg_.time_s);
    const double py = world_pos_cm.Y + s.Y * t;
    const float u = static_cast<float>(px * 0.0000032);
    const float v = static_cast<float>(py * 0.0000032);
    const float n0 = ValueNoise3DTileable(u * 4.0f, v * 4.0f, 0.5f, 16, 101u);
    const float w0 = WorleyNoise3DTileable(u * 4.0f, v * 4.0f, 0.5f, 16, 307u);
    const float d = std::clamp((n0 * 0.55f + w0 * 0.45f) - (1.0f - cfg_.coverage), 0.0f, 1.0f);
    return std::clamp(std::exp(-d * 3.8f * cfg_.shadow_strength), 0.18f, 1.0f);
}

GpuCloudUniforms FVioVolumetricCloudField::MakeGpuUniforms(bool enabled) const {
    GpuCloudUniforms u{};
    u.altitude_coverage[0] = cfg_.base_altitude_cm;
    u.altitude_coverage[1] = cfg_.top_altitude_cm;
    u.altitude_coverage[2] = cfg_.coverage;
    u.altitude_coverage[3] = enabled ? 1.0f : 0.0f;
    u.scattering_wind[0] = cfg_.silver_lining_g;
    u.scattering_wind[1] = cfg_.back_scatter_g;
    u.scattering_wind[2] = cfg_.wind_speed_cm_s * cfg_.time_s;
    u.scattering_wind[3] = cfg_.shadow_strength;
    return u;
}

} // namespace ooo
