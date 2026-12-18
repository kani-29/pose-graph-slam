#include "pose_graph_slam_cpp/scan_processor.hpp"

#include <cmath>

namespace pose_graph_slam_cpp
{

bool ScanProcessor::isValidRange(float range,const sensor_msgs::msg::LaserScan &scan) const
{
    return std::isfinite(range)&& range>=scan.range_min && range<=scan.range_max; 
}

std::vector<Point2> ScanProcessor::process(const sensor_msgs::msg::LaserScan &scan) const 
{
    std::vector<Point2> points;
    points.reserve(scan.ranges.size());

    for(std::size_t i=0;i<scan.ranges.size();++i){
        const float range = scan.ranges[i];

        if (!isVaildRange(range,scan))
        {
            continue;
        }

        const double angle = scan.angle_min + i*scan.angle_increment;

        Point2 point;

        point.x=range*std::cos(angle);
        point.y=range*std::sin(angle);

        points.pushback(point);
    }

    return points;
}
}