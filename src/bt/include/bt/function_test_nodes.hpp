#pragma once
#include "bt/nodes.hpp"

namespace bt {
class ConfigureTestStage : public BT::SyncActionNode {
public:
    ConfigureTestStage(const std::string& name, const BT::NodeConfig& config,
                       std::shared_ptr<SharedState> state)
        : BT::SyncActionNode(name, config), state_(std::move(state)) {}
    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("target"), BT::InputPort<std::string>("action"),
                BT::InputPort<bool>("terminal", false, "End the run at standstill"),
                BT::InputPort<std::string>("turn", "straight", "Intersection direction")};
    }
    BT::NodeStatus tick() override {
        const auto target = getInput<std::string>("target").value();
        const auto action = getInput<std::string>("action").value();
        const auto turn = getInput<std::string>("turn").value();
        const bool terminal = getInput<bool>("terminal").value();
        if ((action != "stop" && action != "change" && action != "intersection") ||
            (turn != "straight" && turn != "left" && turn != "right") ||
            (target != "pedestrian" && target != "barrel" && target != "pothole" && target != "stop_sign") ||
            (action == "intersection" && target != "stop_sign") ||
            (terminal && action != "stop") || (target == "barrel" && action == "stop" && !terminal))
            throw BT::RuntimeError("Invalid function-test stage");
        state_->configure_stage(target, action == "stop" ? Action::STOP :
            action == "change" ? Action::CHANGE : Action::INTERSECTION, terminal,
            turn == "left" ? 1 : turn == "right" ? 2 : 0);
        return BT::NodeStatus::SUCCESS;
    }
private:
    std::shared_ptr<SharedState> state_;
};

class TestStageComplete : public BT::ConditionNode {
public:
    TestStageComplete(const std::string& name, const BT::NodeConfig& config,
                      std::shared_ptr<SharedState> state)
        : BT::ConditionNode(name, config), state_(std::move(state)) {}
    static BT::PortsList providedPorts() { return {}; }
    BT::NodeStatus tick() override {
        return state_->stage_complete() ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }
private:
    std::shared_ptr<SharedState> state_;
};
} // namespace bt
