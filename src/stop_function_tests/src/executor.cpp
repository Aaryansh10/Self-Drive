// Stop-only function-test runner. The main bt_executor remains unmodified.
#include "stop_function_tests/nodes.hpp"

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("bt");
    const auto tree_file = node->declare_parameter<std::string>("tree_file", "");
    const auto detections = node->declare_parameter<std::string>("detections_topic", "/tracked_obstacles");
    const auto stop_action = node->declare_parameter<std::string>("stop_action", "stop");
    const auto change_action = node->declare_parameter<std::string>("lane_change_action", "lane_change");
    const auto timeout = node->declare_parameter<int>("function_test_timeout_ms", 120000);
    if (tree_file.empty() || timeout <= 0) {
        RCLCPP_FATAL(node->get_logger(), "A tree_file and positive function_test_timeout_ms are required");
        rclcpp::shutdown();
        return 1;
    }
    bt::DecisionConfig cfg;
    cfg.confirm_stop = 2;
    cfg.min_distance = 0.05;
    cfg.classes["pedestrian"] = {bt::Action::STOP, 6.0};
    auto state = std::make_shared<bt::SharedState>(cfg, 1.0, [node] { return node->now().seconds(); });
    auto sub = node->create_subscription<fusion_interfaces::msg::TrackedObstacleArray>(
        detections, rclcpp::SensorDataQoS(), [state, node](fusion_interfaces::msg::TrackedObstacleArray::ConstSharedPtr msg) {
            const double age = node->now().seconds() - rclcpp::Time(msg->header.stamp).seconds();
            if (age < -0.05 || age > 0.5) return;
            std::vector<bt::Detection> detections;
            for (const auto& obstacle : msg->obstacles) {
                bt::Detection d;
                d.cls = obstacle.class_name;
                d.distance = obstacle.position_base.x;
                d.local_y = obstacle.position_base.y;
                d.id = obstacle.id;
                d.x = obstacle.position_odom.x; d.y = obstacle.position_odom.y;
                d.valid = true; d.score = 1.0; d.n_pts = obstacle.hits;
                detections.push_back(d);
            }
            state->on_detections(detections);
        });
    auto gate = node->create_publisher<std_msgs::msg::Bool>(
        "/lane_follow/enable", rclcpp::QoS(1).reliable().transient_local());
    gate->publish(std_msgs::msg::Bool{});
    auto result = node->create_publisher<std_msgs::msg::String>(
        "/function_test/result", rclcpp::QoS(1).reliable().transient_local());
    auto targets = std::make_shared<bt::StopTestTargets>();
    BT::BehaviorTreeFactory factory;
    factory.registerNodeType<bt::WaitForStopTestTarget>("WaitForStopTestTarget", node, targets);
    factory.registerNodeType<bt::StopTestLaneChange>("StopTestLaneChange", BT::RosNodeParams(node, change_action), targets);
    factory.registerNodeType<bt::StopTestPedestrianClear>("StopTestPedestrianClear", state);
    factory.registerNodeType<bt::StopTestStop>("FunctionTestStop", BT::RosNodeParams(node, stop_action));
    factory.registerNodeType<bt::HoldFunctionTest>("HoldFunctionTest", gate, result);
    factory.registerNodeType<bt::LaneFollowing>("LaneFollowing", gate);
    factory.registerNodeType<bt::DisableLaneFollowing>("DisableLaneFollowing", gate);
    factory.registerNodeType<bt::RetryOnNextTick>("RetryOnNextTick");
    auto bb = BT::Blackboard::create();
    bb->set("function_test_timeout_ms", static_cast<unsigned>(timeout));
    auto tree = factory.createTreeFromFile(tree_file, bb);
    rclcpp::Rate rate(20.0);
    while (rclcpp::ok()) {
        rclcpp::spin_some(node);
        tree.tickOnce();
        rate.sleep();
    }
    tree.haltTree();
    rclcpp::shutdown();
}
