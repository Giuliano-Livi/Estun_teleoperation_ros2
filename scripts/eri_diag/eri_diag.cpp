// eri_diag.cpp - ESTUN ERI diagnostic without ROS and without Docker.
//
//   eri_diag ROBOT_IP                    read-only: connection, status flags, controller error message
//   eri_diag ROBOT_IP --request-control  also asks the controller for control, then releases it
//
// No motion command is ever sent: the only "action" is getControlRobot() followed by
// releaseControlOverRobot(), which is exactly the step where estun_control_node fails
// ("GetControlRobot timeout"). Run it on a PC with Docker and on one without, and compare.

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <thread>

#include "ERIParamManager.h"

namespace {
std::atomic<unsigned> packets{0};
std::atomic<bool> robot_error{false};
std::atomic<bool> end_point{false};
std::atomic<double> joint0{0.0}, cpos0{0.0}, cpos1{0.0}, cpos2{0.0};

void status_callback(RobotStatus status) {
  robot_error.store(status.isRobotError, std::memory_order_relaxed);
  end_point.store(status.isEndPoint, std::memory_order_relaxed);
  joint0.store(status.jointValue[0], std::memory_order_relaxed);
  cpos0.store(status.worldCpos[0], std::memory_order_relaxed);
  cpos1.store(status.worldCpos[1], std::memory_order_relaxed);
  cpos2.store(status.worldCpos[2], std::memory_order_relaxed);
  packets.fetch_add(1, std::memory_order_release);
}
void *realtime_check(void *) { return nullptr; }

// The SDK wants real-time threads (SCHED_RR 51 for 1.0.0.17). Report, but keep going.
void check_realtime() {
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  sched_param priority{};
  priority.sched_priority = 51;
  pthread_attr_setinheritsched(&attributes, PTHREAD_EXPLICIT_SCHED);
  pthread_attr_setschedpolicy(&attributes, SCHED_RR);
  pthread_attr_setschedparam(&attributes, &priority);
  pthread_t thread;
  const int error = pthread_create(&thread, &attributes, realtime_check, nullptr);
  pthread_attr_destroy(&attributes);
  if (error) {
    std::cout << "REALTIME_FAIL: SCHED_RR 51: " << std::strerror(error)
              << " (continuing; run setup_eri_realtime.sh on a native PC)\n";
  } else {
    pthread_join(thread, nullptr);
    std::cout << "REALTIME_OK: SCHED_RR 51\n";
  }
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--request-control") != 0)) {
    std::cerr << "Usage: " << argv[0] << " ROBOT_IP [--request-control]\n";
    return 2;
  }
  const bool request_control = argc == 3;
  check_realtime();

  try {
    ERIParamManager eri;
    eri.setRobotStatusCallback(status_callback);
    const int configured = eri.setCommunicationParam(argv[1], 61210, 61211, 61212);
    std::cout << "setCommunicationParam=" << configured << '\n';

    bool connected = false;
    for (int attempt = 0; attempt < 10 && !connected; ++attempt) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      char cmd = 0, servo = 0, udp = 0;
      eri.getRobotConnStatus(cmd, servo, udp);
      const unsigned received = packets.load(std::memory_order_acquire);
      std::cout << "cmd=" << int(cmd) << " servo=" << int(servo) << " udp=" << int(udp)
                << " status_packets=" << received << '\n';
      connected = cmd && servo && udp && received > 0;
    }
    std::cout << "CONNECTION: " << (connected ? "OK" : "FAIL (no status stream)") << '\n';

    std::cout << std::setprecision(8)
              << "STATUS isRobotError=" << robot_error.load()
              << " isEndPoint=" << end_point.load()
              << " joint0=" << joint0.load()
              << " worldCpos(x y z)=" << cpos0.load() << ' ' << cpos1.load() << ' '
              << cpos2.load() << '\n';

    int error_id = 0;
    char error_message[4096] = {0};
    const bool got = eri.getCurErrMsg(error_id, error_message);
    std::cout << "CONTROLLER_ERROR query=" << (got ? "answered" : "NO ANSWER")
              << " id=" << error_id << " message=\"" << error_message << "\"\n";

    if (!request_control) {
      std::cout << "Read-only run finished. Add --request-control to test the control request.\n";
      return connected ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    std::cout << "Requesting control of the robot (no motion will be commanded)...\n";
    const auto start = std::chrono::steady_clock::now();
    const bool granted = eri.getControlRobot();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - start).count();
    std::cout << "GET_CONTROL: " << (granted ? "GRANTED" : "REFUSED / TIMEOUT") << " after "
              << elapsed_ms << " ms\n";
    if (granted) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      std::cout << "RELEASE_CONTROL: "
                << (eri.releaseControlOverRobot() ? "done" : "FAILED") << '\n';
    }
    return granted ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception &exception) {
    std::cerr << "SDK_ERROR: " << exception.what() << '\n';
    return 4;
  }
}
