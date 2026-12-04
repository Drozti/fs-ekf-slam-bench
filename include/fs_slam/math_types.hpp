#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace fs_slam {

constexpr double kPi = 3.14159265358979323846;

// Maps any angle to [-pi, pi), matching Python: (angle + pi) % (2*pi) - pi.
inline double normalize_angle(double angle) {
    double a = std::fmod(angle + kPi, 2.0 * kPi);
    if (a < 0.0) {
        a += 2.0 * kPi;
    }
    return a - kPi;
}

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

// Rear-axle 4D robot state: [x, y, v, yaw]
struct RobotState {
    double x = 0.0;
    double y = 0.0;
    double v = 0.0;
    double yaw = 0.0;
};

struct Quaternion {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double w = 1.0;
};

inline double quaternion_to_yaw(const Quaternion& q) {
    const double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    const double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return std::atan2(siny_cosp, cosy_cosp);
}

inline double gravity_x_from_quaternion(const Quaternion& q, double g = 9.81) {
    return 2.0 * (q.x * q.z + q.w * q.y) * g;
}

struct Mat2 {
    double a00 = 0.0, a01 = 0.0;
    double a10 = 0.0, a11 = 0.0;

    double det() const { return a00 * a11 - a01 * a10; }

    bool invert(Mat2& inv, double eps = 1e-12) const {
        const double d = det();
        if (std::abs(d) < eps) {
            return false;
        }
        const double inv_d = 1.0 / d;
        inv.a00 = a11 * inv_d;
        inv.a01 = -a01 * inv_d;
        inv.a10 = -a10 * inv_d;
        inv.a11 = a00 * inv_d;
        return true;
    }
};

struct Mat3 {
    std::array<double, 9> d{};

    double& operator()(std::size_t r, std::size_t c) { return d[r * 3 + c]; }
    double operator()(std::size_t r, std::size_t c) const { return d[r * 3 + c]; }

    static Mat3 identity() {
        Mat3 m;
        m(0, 0) = 1.0;
        m(1, 1) = 1.0;
        m(2, 2) = 1.0;
        return m;
    }

    bool invert(Mat3& inv, double eps = 1e-12) const {
        const double c00 = d[4] * d[8] - d[5] * d[7];
        const double c01 = -(d[3] * d[8] - d[5] * d[6]);
        const double c02 = d[3] * d[7] - d[4] * d[6];
        const double det = d[0] * c00 + d[1] * c01 + d[2] * c02;
        if (std::abs(det) < eps) {
            return false;
        }
        const double inv_det = 1.0 / det;
        inv.d[0] = c00 * inv_det;
        inv.d[1] = -(d[1] * d[8] - d[2] * d[7]) * inv_det;
        inv.d[2] = (d[1] * d[5] - d[2] * d[4]) * inv_det;
        inv.d[3] = c01 * inv_det;
        inv.d[4] = (d[0] * d[8] - d[2] * d[6]) * inv_det;
        inv.d[5] = -(d[0] * d[5] - d[2] * d[3]) * inv_det;
        inv.d[6] = c02 * inv_det;
        inv.d[7] = -(d[0] * d[7] - d[1] * d[6]) * inv_det;
        inv.d[8] = (d[0] * d[4] - d[1] * d[3]) * inv_det;
        return true;
    }
};

struct Mat4 {
    std::array<double, 16> d{};

    double& operator()(std::size_t r, std::size_t c) { return d[r * 4 + c]; }
    double operator()(std::size_t r, std::size_t c) const { return d[r * 4 + c]; }

    static Mat4 identity() {
        Mat4 m;
        for (std::size_t i = 0; i < 4; ++i) {
            m(i, i) = 1.0;
        }
        return m;
    }
};

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols, double val = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, val) {}

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }

    double& operator()(std::size_t r, std::size_t c) { return data_[r * cols_ + c]; }
    double operator()(std::size_t r, std::size_t c) const { return data_[r * cols_ + c]; }
    double* row_ptr(std::size_t r) { return data_.data() + r * cols_; }
    const double* row_ptr(std::size_t r) const { return data_.data() + r * cols_; }

    void resize_preserve(std::size_t new_rows, std::size_t new_cols, double fill = 0.0) {
        std::vector<double> next(new_rows * new_cols, fill);
        const std::size_t copy_r = std::min(rows_, new_rows);
        const std::size_t copy_c = std::min(cols_, new_cols);
        for (std::size_t r = 0; r < copy_r; ++r) {
            for (std::size_t c = 0; c < copy_c; ++c) {
                next[r * new_cols + c] = data_[r * cols_ + c];
            }
        }
        rows_ = new_rows;
        cols_ = new_cols;
        data_.swap(next);
    }

    void symmetrize() {
        if (rows_ != cols_) {
            return;
        }
        for (std::size_t r = 0; r < rows_; ++r) {
            for (std::size_t c = r + 1; c < cols_; ++c) {
                const double avg = 0.5 * ((*this)(r, c) + (*this)(c, r));
                (*this)(r, c) = avg;
                (*this)(c, r) = avg;
            }
        }
    }

    // Cholesky positive semi-definiteness check with tiny numerical jitter tolerance.
    bool is_psd(double tol = 1e-10) const {
        if (rows_ != cols_ || rows_ == 0) {
            return false;
        }
        std::vector<double> L(rows_ * rows_, 0.0);
        for (std::size_t i = 0; i < rows_; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = (*this)(i, j);
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= L[i * rows_ + k] * L[j * rows_ + k];
                }
                if (i == j) {
                    if (sum < -tol) {
                        return false;
                    }
                    L[i * rows_ + j] = (sum > 0.0) ? std::sqrt(sum) : 0.0;
                } else {
                    const double diag = L[j * rows_ + j];
                    L[i * rows_ + j] = (diag > 1e-15) ? (sum / diag) : 0.0;
                }
            }
        }
        return true;
    }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;
};

}  // namespace fs_slam
