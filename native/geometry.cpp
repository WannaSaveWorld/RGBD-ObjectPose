#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" std::size_t rgbd_backproject(
    const std::uint16_t* depth, const std::uint8_t* mask, int width, int height,
    double scale, const double* inverse_k, double* points) {
    std::size_t count = 0;
    for (int v = 0; v < height; ++v) {
        for (int u = 0; u < width; ++u) {
            const auto index = static_cast<std::size_t>(v) * width + u;
            if (depth[index] == 0 || (mask && mask[index] == 0)) {
                continue;
            }
            const double z = depth[index] * scale;
            for (int axis = 0; axis < 3; ++axis) {
                const auto k = inverse_k + 3 * axis;
                points[3 * count + axis] = z * (k[0] * u + k[1] * v + k[2]);
            }
            ++count;
        }
    }
    return count;
}

extern "C" double rgbd_visible_score(
    const double* points, std::size_t count, const double* transform, const double* k,
    const std::uint16_t* depth, const std::uint8_t* mask, int width, int height,
    double scale, double tolerance, double* zbuffer) {
    const auto pixel_count = static_cast<std::size_t>(width) * height;
    std::fill_n(zbuffer, pixel_count, std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < count; ++i) {
        const auto* p = points + i * 3;
        double q[3];
        for (int axis = 0; axis < 3; ++axis) {
            const auto* row = transform + 4 * axis;
            q[axis] = row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
        }
        if (q[2] <= 0) {
            continue;
        }
        const double homogeneous = k[6] * q[0] + k[7] * q[1] + k[8] * q[2];
        const double u = std::nearbyint((k[0] * q[0] + k[1] * q[1] + k[2] * q[2]) / homogeneous);
        const double v = std::nearbyint((k[3] * q[0] + k[4] * q[1] + k[5] * q[2]) / homogeneous);
        if (!(u >= 0 && u < width && v >= 0 && v < height)) {
            continue;
        }
        const auto index = static_cast<std::size_t>(v) * width + static_cast<std::size_t>(u);
        zbuffer[index] = std::min(zbuffer[index], q[2]);
    }
    double score = 0;
    std::size_t target_count = 0;
    for (std::size_t i = 0; i < pixel_count; ++i) {
        if (depth[i] == 0) {
            continue;
        }
        target_count += mask[i] != 0;
        const double delta = zbuffer[i] - depth[i] * scale;
        if (delta < -tolerance) {
            --score;
        } else if (mask[i] && std::abs(delta) <= tolerance) {
            ++score;
        }
    }
    return score / std::max<std::size_t>(1, target_count);
}
