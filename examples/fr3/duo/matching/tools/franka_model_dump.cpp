// Read-only libfranka model dump (no motion, no control): connects, reads the robot state once,
// loads the model, and evaluates mass(q) and gravity(q) at every pose of a text file (7 numbers/line).
// Output: JSON to stdout.   franka_model_dump <ip> <poses.txt>
#include <franka/exception.h>
#include <franka/model.h>
#include <franka/robot.h>

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

template <size_t N>
static std::string arr(const std::array<double, N>& a) {
  std::ostringstream s;
  s << std::setprecision(17) << "[";
  for (size_t i = 0; i < N; i++) s << (i ? "," : "") << a[i];
  return s.str() + "]";
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: franka_model_dump <ip> <poses.txt>\n";
    return 2;
  }
  std::vector<std::array<double, 7>> poses;
  std::ifstream f(argv[2]);
  for (std::string line; std::getline(f, line);) {
    std::istringstream ls(line);
    std::array<double, 7> q{};
    size_t n = 0;
    while (n < 7 && ls >> q[n]) n++;
    if (n == 7) poses.push_back(q);
  }
  try {
    franka::Robot robot(argv[1], franka::RealtimeConfig::kIgnore);
    franka::RobotState st = robot.readOnce();
    franka::Model model = robot.loadModel();
    const std::array<double, 9> I0{};
    const std::array<double, 3> c0{};
    std::cout << std::setprecision(17) << "{\"q_now\":" << arr(st.q) << ",\"m_ee\":" << st.m_ee << ",\"I_ee\":" << arr(st.I_ee)
              << ",\"F_x_Cee\":" << arr(st.F_x_Cee) << ",\"m_load\":" << st.m_load << ",\"I_load\":" << arr(st.I_load)
              << ",\"F_x_Cload\":" << arr(st.F_x_Cload) << ",\"m_total\":" << st.m_total << ",\"I_total\":" << arr(st.I_total)
              << ",\"F_x_Ctotal\":" << arr(st.F_x_Ctotal) << ",\"F_T_EE\":" << arr(st.F_T_EE)
              << ",\"mass_now_state\":" << arr(model.mass(st)) << ",\"poses\":[";
    for (size_t i = 0; i < poses.size(); i++) {
      const auto& q = poses[i];
      std::cout << (i ? "," : "") << "{\"q\":" << arr(q) << ",\"M\":" << arr(model.mass(q, st.I_total, st.m_total, st.F_x_Ctotal))
                << ",\"M_noload\":" << arr(model.mass(q, I0, 0.0, c0))
                << ",\"g\":" << arr(model.gravity(q, st.m_total, st.F_x_Ctotal))
                << ",\"g_noload\":" << arr(model.gravity(q, 0.0, c0)) << "}";
    }
    std::cout << "]}\n";
  } catch (const franka::Exception& e) {
    std::cerr << "libfranka: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
