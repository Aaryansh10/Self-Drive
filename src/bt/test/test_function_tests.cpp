#include <cstdlib>
#include <filesystem>
#include <iostream>
#include "bt/function_test_nodes.hpp"
#define CHECK(e) do { if (!(e)) { std::cerr << "FAIL " << __LINE__ << ": " #e "\n"; std::exit(1); } } while (0)
using Status = BT::NodeStatus;

struct Scenario {
    double time = 1.0;
    std::shared_ptr<bt::SharedState> state;
    bool lane = false, terminal = false;
    int stops = 0, changes = 0, turns = 0, canceled_changes = 0;
    Status stop_result = Status::RUNNING, change_result = Status::RUNNING, turn_result = Status::RUNNING;
    uint8_t turn = 99;
    Scenario() {
        bt::DecisionConfig cfg;
        cfg.min_distance = 0.05;
        cfg.confirm_stop = cfg.confirm_change = 1;
        state = std::make_shared<bt::SharedState>(cfg, 1.0, [this] { return time; });
    }
    void detect(const char* cls, long id = 1, double x = 10) {
        bt::Detection d;
        d.cls=cls; d.id=id; d.x=x; d.distance=4; d.valid=true; d.score=1; d.n_pts=5;
        time += 0.1;
        state->on_detections({d});
    }
};

class ActionStub : public BT::StatefulActionNode {
public:
    ActionStub(const std::string& n, const BT::NodeConfig& c, Scenario* s, int kind)
        : BT::StatefulActionNode(n,c), s_(s), kind_(kind) {}
    static BT::PortsList providedPorts() {
        return {BT::InputPort<double>("distance"), BT::InputPort<int>("obstacle_id"),
                BT::InputPort<std::string>("target_class", "", "Explicit hold"),
                BT::InputPort<bool>("terminal_stop", false, "Terminal hold")};
    }
    Status onStart() override {
        sent_ = s_->state->current();
        if (kind_ == 0) {
            ++s_->stops;
            s_->terminal = s_->state->terminal_stop(sent_) || getInput<bool>("terminal_stop").value();
        } else if (kind_ == 1) {
            ++s_->changes;
        } else {
            ++s_->turns;
            CHECK(!s_->lane);
            sent_ = s_->state->active_intersection();
            CHECK(!sent_.needs_stop);
            CHECK(s_->state->peek_turn(s_->turn));
        }
        return result();
    }
    Status onRunning() override { return result(); }
    void onHalted() override { if (kind_==1) ++s_->canceled_changes; }
private:
    Status result() {
        const auto result = kind_==0 ? s_->stop_result : kind_==1 ? s_->change_result : s_->turn_result;
        if (result==Status::SUCCESS) {
            if (kind_==2) s_->state->complete_intersection(sent_);
            else s_->state->mark_handled(sent_);
        }
        return result;
    }
    Scenario* s_;
    int kind_;
    bt::Decision sent_;
};

class LaneStub : public BT::StatefulActionNode {
public:
    LaneStub(const std::string& n, const BT::NodeConfig& c, Scenario* s)
        : BT::StatefulActionNode(n,c), s_(s) {}
    static BT::PortsList providedPorts() { return {}; }
    Status onStart() override { s_->lane=true; return Status::RUNNING; }
    Status onRunning() override { return Status::RUNNING; }
    void onHalted() override {}
private:
    Scenario* s_;
};

BT::Tree make_tree(Scenario& s, const std::string& file) {
    BT::BehaviorTreeFactory f;
    f.registerNodeType<bt::ConfigureTestStage>("ConfigureTestStage", s.state);
    f.registerNodeType<bt::TestStageComplete>("TestStageComplete", s.state);
    f.registerNodeType<bt::DecideAction>("DecideAction", s.state);
    f.registerNodeType<bt::BeginIntersection>("BeginIntersection", s.state);
    f.registerNodeType<bt::RetryOnNextTick>("RetryOnNextTick");
    f.registerNodeType<ActionStub>("StopRobot", &s, 0);
    f.registerNodeType<ActionStub>("LaneChange", &s, 1);
    f.registerNodeType<ActionStub>("Intersection", &s, 2);
    f.registerSimpleAction("EnableLaneFollowing", [&s](BT::TreeNode&) { s.lane=true; return Status::SUCCESS; });
    f.registerSimpleAction("DisableLaneFollowing", [&s](BT::TreeNode&) { s.lane=false; return Status::SUCCESS; });
    f.registerNodeType<LaneStub>("LaneFollowing", &s);
    return f.createTreeFromFile(std::string(TEST_TREE_DIR) + "/" + file + ".xml");
}

int main() {
    rclcpp::init(0, nullptr);
    { // Verify the real ROS goal builder carries the stage's terminal contract.
        Scenario s;
        s.state->configure_stage("barrel", bt::Action::STOP, true, 0);
        s.detect("barrel");
        auto node = std::make_shared<rclcpp::Node>("terminal_goal_contract_test");
        BT::NodeConfig conf;
        bt::StopRobot client("stop", conf, BT::RosNodeParams(node, "stop"), s.state, 0.0);
        stop_interfaces::action::Stop::Goal goal;
        CHECK(client.setGoal(goal));
        CHECK(goal.terminal_stop && goal.target_class == "barrel" && goal.obstacle_distance == 4.0F);
    }
    // Parse every standalone tree and integration tail, resolving real include paths.
    for (const auto& file : std::filesystem::directory_iterator(TEST_TREE_DIR)) {
        if (file.path().extension() != ".xml" || file.path().stem() == "common") continue;
        Scenario s;
        auto tree = make_tree(s, file.path().stem());
        CHECK(tree.tickOnce()==Status::RUNNING);
        tree.haltTree();
    }
    for (const auto& name : {"fv_4_obstacle_lane_change", "fvi_2_curved_lane_change", "fvii_1_pothole", "fv_3_pedestrian_lane_change"}) {
        Scenario s;
        auto tree=make_tree(s,name);
        tree.tickOnce();
        const std::string n(name);
        const char* cls = n=="fvii_1_pothole" ? "pothole" : n=="fv_3_pedestrian_lane_change" ? "pedestrian" : "barrel";
        s.detect(cls); tree.tickOnce(); CHECK(s.changes==1 && s.stops==0);
        s.change_result=Status::FAILURE; tree.tickOnce();
        s.change_result=Status::RUNNING; tree.tickOnce(); CHECK(s.changes==2 && s.stops==0);
        s.change_result=Status::SUCCESS; tree.tickOnce();
        if (std::string(cls)=="barrel") {
            s.detect("barrel"); tree.tickOnce(); CHECK(s.stops==0); // bypassed obstacle is not the finish
        }
        s.detect("barrel",2,30); tree.tickOnce(); CHECK(s.stops==1 && s.terminal);
        s.time += 3; tree.tickOnce(); CHECK(s.stops==1); // active stop survives stale perception
        s.stop_result=Status::SUCCESS; tree.tickOnce(); CHECK(!s.lane);
        for(int i=0;i<5;++i) tree.tickOnce();
        CHECK(s.stops==1 && s.changes==2 && !s.lane);
    }
    for (const auto& name : {"fiii_1_lane_keeping", "fiii_2_left_turn", "fiii_3_right_turn"}) {
        Scenario s;
        auto tree=make_tree(s,name); tree.tickOnce();
        s.detect("unknown"); tree.tickOnce(); CHECK(s.stops==0 && s.turns==0);
        s.detect("barrel"); tree.tickOnce(); CHECK(s.stops==0);
        s.detect("stop_sign"); tree.tickOnce(); CHECK(s.stops==1 && !s.terminal);
        s.stop_result=Status::SUCCESS; tree.tickOnce(); tree.tickOnce();
        CHECK(s.turns==1);
        CHECK(s.turn== (std::string(name)=="fiii_2_left_turn" ? 1 : std::string(name)=="fiii_3_right_turn" ? 2 : 0));
        s.turn_result=Status::SUCCESS; tree.tickOnce();
        s.stop_result=Status::RUNNING;
        s.detect("barrel",3,30); tree.tickOnce(); CHECK(s.stops==2 && s.terminal);
        s.stop_result=Status::SUCCESS; tree.tickOnce(); CHECK(!s.lane);
    }
    {
        Scenario s;
        auto tree=make_tree(s,"fv_2_dynamic_pedestrian"); tree.tickOnce();
        s.detect("barrel"); tree.tickOnce(); CHECK(s.stops==0);
        s.detect("pedestrian"); tree.tickOnce(); CHECK(s.stops==1 && !s.terminal);
        s.time+=10; tree.tickOnce(); CHECK(s.stops==1);
        s.stop_result=Status::SUCCESS; tree.tickOnce();
        s.stop_result=Status::RUNNING;
        s.detect("barrel",2,30); tree.tickOnce(); CHECK(s.stops==2 && s.terminal);
    }
    {
        Scenario s;
        auto tree=make_tree(s,"fv_1_static_pedestrian"); tree.tickOnce();
        s.detect("pedestrian"); tree.tickOnce(); CHECK(s.terminal);
        s.stop_result=Status::SUCCESS; tree.tickOnce(); CHECK(!s.lane);
    }
    {
        Scenario s;
        auto tree=make_tree(s,"fv_4_obstacle_lane_change"); tree.tickOnce();
        s.detect("barrel"); tree.tickOnce();
        s.detect("pedestrian",2,20); tree.tickOnce();
        CHECK(s.stops==1 && !s.terminal && s.canceled_changes==1);
        s.stop_result=Status::SUCCESS; tree.tickOnce();
        s.time += 0.6; // Expire the decider's short pedestrian dropout hold.
        s.detect("barrel"); tree.tickOnce(); CHECK(s.changes==2);
    }
    rclcpp::shutdown();
    std::cout << "PASS: all function XMLs, stage ordering, retries, terminal holds, obstacle memory and pedestrian preemption\n";
}
