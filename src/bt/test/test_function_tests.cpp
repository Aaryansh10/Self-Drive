#include <cstdlib>
#include <iostream>
#include <thread>
#include "bt/function_test_nodes.hpp"

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAIL " << __LINE__ << ": " #expr "\n"; std::exit(1); } } while (0)
using Status = BT::NodeStatus;

struct Scenario {
    double time = 1.0;
    std::shared_ptr<bt::SharedState> state;
    bool lane = false, barrel = false;
    bool stop_reached = false;
    int turns = 0, sign_stops = 0, finish_stops = 0, emergency_stops = 0;
    uint8_t direction = 255;
    Status stop_result = Status::RUNNING, turn_result = Status::RUNNING;
    std::string result;
    Scenario() {
        bt::DecisionConfig cfg;
        cfg.confirm_intersection = 1;
        cfg.classes["sign"] = {bt::Action::NONE, 5.0, true};
        cfg.classes["stopline"] = {bt::Action::INTERSECTION, 3.96};
        state = std::make_shared<bt::SharedState>(cfg, 1.0, [this] { return time; });
    }
    void line(bool real_sign) {
        bt::Detection line;
        line.cls = "stopline"; line.valid = true; line.score = 1.0;
        line.n_pts = 10; line.distance = 3.0;
        std::vector<bt::Detection> detections{line};
        if (real_sign) { line.cls = "sign"; detections.push_back(line); }
        state->on_intersection_detections(detections);
    }
};

class StopStub : public BT::StatefulActionNode {
public:
    StopStub(const std::string& n, const BT::NodeConfig& c, Scenario* s)
        : BT::StatefulActionNode(n, c), s_(s) {}
    static BT::PortsList providedPorts() { return bt::FunctionTestStop::providedPorts(); }
    Status onStart() override {
        const auto cls = getInput<std::string>("target_class").value();
        const double distance = getInput<double>("distance").value();
        if (cls == "stop_sign") {
            ++s_->sign_stops;
            setOutput("stopped", false);
            CHECK(distance == 3.0);
            CHECK(getInput<double>("max_gap").value() == 0.30);
        } else if (distance == 0.0) { ++s_->emergency_stops; return Status::SUCCESS; }
        else {
            ++s_->finish_stops;
            CHECK(s_->turns == 1);
            CHECK(distance == 4.0);
            CHECK(getInput<double>("max_gap").value() == 0.9144);
        }
        return s_->stop_result;
    }
    Status onRunning() override {
        if (getInput<std::string>("target_class").value() == "stop_sign" && s_->stop_reached)
            setOutput("stopped", true);
        return s_->stop_result;
    }
    void onHalted() override {}
private:
    Scenario* s_;
};

class TurnStub : public BT::StatefulActionNode {
public:
    TurnStub(const std::string& n, const BT::NodeConfig& c, Scenario* s)
        : BT::StatefulActionNode(n, c), s_(s) {}
    static BT::PortsList providedPorts() { return {}; }
    Status onStart() override {
        CHECK(!s_->lane);
        CHECK(!s_->state->active_intersection().needs_stop);
        CHECK(s_->state->peek_turn(s_->direction));
        ++s_->turns;
        return outcome();
    }
    Status onRunning() override { return outcome(); }
    void onHalted() override {}
private:
    Status outcome() {
        if (s_->turn_result == Status::SUCCESS)
            s_->state->complete_intersection(s_->state->active_intersection());
        return s_->turn_result;
    }
    Scenario* s_;
};

class LaneStub : public BT::StatefulActionNode {
public:
    LaneStub(const std::string& n, const BT::NodeConfig& c, Scenario* s)
        : BT::StatefulActionNode(n, c), s_(s) {}
    static BT::PortsList providedPorts() { return {}; }
    Status onStart() override { s_->lane = true; return Status::RUNNING; }
    Status onRunning() override { return Status::RUNNING; }
    void onHalted() override { s_->lane = false; }
private:
    Scenario* s_;
};

class FinishStub : public BT::StatefulActionNode {
public:
    FinishStub(const std::string& n, const BT::NodeConfig& c, Scenario* s)
        : BT::StatefulActionNode(n, c), s_(s) {}
    static BT::PortsList providedPorts() { return bt::WaitForFinishBarrel::providedPorts(); }
    Status onStart() override { return onRunning(); }
    Status onRunning() override {
        if (!s_->barrel) return Status::RUNNING;
        setOutput("distance", 4.0);
        return Status::SUCCESS;
    }
    void onHalted() override {}
private:
    Scenario* s_;
};

class HoldStub : public BT::StatefulActionNode {
public:
    HoldStub(const std::string& n, const BT::NodeConfig& c, Scenario* s)
        : BT::StatefulActionNode(n, c), s_(s) {}
    static BT::PortsList providedPorts() { return bt::HoldFunctionTest::providedPorts(); }
    Status onStart() override {
        s_->result = getInput<std::string>("result").value();
        return onRunning();
    }
    Status onRunning() override { s_->lane = false; return Status::RUNNING; }
    void onHalted() override {}
private:
    Scenario* s_;
};

BT::Tree make_tree(Scenario& s, const std::string& file, int timeout = 120000) {
    BT::BehaviorTreeFactory factory;
    factory.registerNodeType<bt::ConfigureFunctionTest>("ConfigureFunctionTest", s.state);
    factory.registerNodeType<bt::WaitForTestIntersection>("WaitForTestIntersection", s.state);
    factory.registerNodeType<bt::MarkIntersectionStopped>("MarkIntersectionStopped", s.state);
    factory.registerNodeType<bt::RetryOnNextTick>("RetryOnNextTick");
    factory.registerNodeType<bt::WaitForFunctionTestStop>("WaitForFunctionTestStop");
    factory.registerNodeType<StopStub>("FunctionTestStop", &s);
    factory.registerNodeType<TurnStub>("Intersection", &s);
    factory.registerNodeType<LaneStub>("LaneFollowing", &s);
    factory.registerNodeType<FinishStub>("WaitForFinishBarrel", &s);
    factory.registerNodeType<HoldStub>("HoldFunctionTest", &s);
    factory.registerSimpleAction("DisableLaneFollowing", [&s](BT::TreeNode&) {
        s.lane = false; return Status::SUCCESS;
    });
    auto bb = BT::Blackboard::create();
    bb->set("function_test_timeout_ms", static_cast<unsigned>(timeout));
    return factory.createTreeFromFile(std::string(TEST_TREE_DIR) + "/" + file + ".xml", bb);
}

int main() {
    const std::vector<std::string> files = {"turn_left", "turn_right", "intersection_lane_keeping",
        "intersection_left_turn", "intersection_right_turn"};
    const std::vector<uint8_t> directions = {1, 2, 0, 1, 2};
    for (size_t i = 0; i < files.size(); ++i) {
        const bool stop_required = i >= 2;
        Scenario s;
        auto tree = make_tree(s, files[i]);
        tree.tickOnce();
        CHECK(s.lane && s.turns == 0 && s.finish_stops == 0);
        s.line(stop_required);
        tree.tickOnce();
        if (stop_required) {
            CHECK(s.sign_stops == 1 && s.turns == 0 && s.lane);
            s.time += 30;  // Accepted stop must survive lost perception.
            tree.tickOnce();
            CHECK(s.sign_stops == 1 && s.turns == 0);
            s.stop_reached = true;
            tree.tickOnce();
        }
        CHECK(s.turns == 1 && s.direction == directions[i] && !s.lane);
        s.turn_result = Status::SUCCESS;
        if (stop_required) s.stop_result = Status::SUCCESS;
        tree.tickOnce();
        CHECK(s.lane && s.finish_stops == 0 && s.result.empty());
        s.stop_result = Status::RUNNING;
        s.barrel = true;
        tree.tickOnce();
        CHECK(s.finish_stops == 1 && s.lane && s.result.empty());
        s.stop_result = Status::SUCCESS;
        tree.tickOnce();
        CHECK(s.result == "completed" && !s.lane);
        for (int n = 0; n < 20; ++n) tree.tickOnce();
        CHECK(s.turns == 1 && s.finish_stops == 1 && s.emergency_stops == 0);
        uint8_t unused;
        CHECK(!s.state->peek_turn(unused));
    }
    for (size_t i = 2; i < files.size(); ++i) {
        Scenario s;
        auto tree = make_tree(s, files[i]);
        s.line(false);
        tree.tickOnce();
        CHECK(s.result.empty() && s.lane && s.sign_stops == 1 && s.turns == 0);
        s.stop_reached = true;
        tree.tickOnce();
        CHECK(s.turns == 1 && !s.lane);
    }
    {  // Action failure is terminal, never a lane-follow fallback or turn retry.
        Scenario s;
        auto tree = make_tree(s, "turn_left");
        s.line(false);
        s.turn_result = Status::FAILURE;
        tree.tickOnce();
        CHECK(s.result == "failed" && s.turns == 1 && !s.lane);
        for (int n = 0; n < 10; ++n) tree.tickOnce();
        CHECK(s.turns == 1 && s.emergency_stops == 1);
        uint8_t turn;
        CHECK(s.state->peek_turn(turn) && turn == 1);
    }
    {  // A barrel detected before the turn completes cancels the turn and stops.
        Scenario s;
        auto tree = make_tree(s, "turn_left");
        s.line(false);
        tree.tickOnce();
        CHECK(s.turns == 1 && s.result.empty());
        s.barrel = true;
        tree.tickOnce();
        CHECK(s.result == "failed" && s.emergency_stops == 1 && !s.lane);
    }
    {  // Missing perception must finish with failure within the test budget.
        Scenario s;
        auto tree = make_tree(s, "turn_right", 10);
        tree.tickOnce();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        tree.tickOnce();
        CHECK(s.result == "failed" && !s.lane && s.emergency_stops == 1);
    }
    std::cout << "All five function trees: ordering, direction, finish latch and failures passed\n";
}
