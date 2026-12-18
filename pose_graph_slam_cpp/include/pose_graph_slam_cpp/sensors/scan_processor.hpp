
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

#include <sensor_msgs/msg/laser_scan.hpp>

#include "pose_graph_slam_cpp/sensors/lidar.hpp"

namespace pose_graph_slam_cpp
{

class ScanProcessor
{
public:

    explicit ScanProcessor(
        double min_range = 0.1,
        double max_range = 10.0)
        : min_range_(min_range),
          max_range_(max_range)
    {
        if (min_range_ < 0.0 || max_range_ <= min_range_)
        {
            throw std::invalid_argument(
                "Invalid scan range limits"
            );
        }
    }

    LaserScan2D process(
        const sensor_msgs::msg::LaserScan& scan) const
    {
        LaserScan2D result;

        result.angle_min = scan.angle_min;
        result.angle_max = scan.angle_max;
        result.angle_increment = scan.angle_increment;
        result.range_min = scan.range_min;
        result.range_max = scan.range_max;
        result.original_size = scan.ranges.size();

        result.points.reserve(scan.ranges.size());

        for (std::size_t i = 0; i < scan.ranges.size(); ++i)
        {
            const double range = scan.ranges[i];

            // Reject invalid measurements.
            if (!std::isfinite(range))
            {
                continue;
            }

            // Reject measurements outside our limits.
            if (range < min_range_ || range > max_range_)
            {
                continue;
            }

            const double angle =
                scan.angle_min +
                static_cast<double>(i) * scan.angle_increment;

            const double x = range * std::cos(angle);
            const double y = range * std::sin(angle);

            result.points.emplace_back(x, y);
        }

        return result;
    }

private:

    double min_range_;
    double max_range_;
};

}  // namespace pose_graph_slam_cpp
