"""Exercise the actual reroute-list swap loop on synthetic IDs; this is not a routing result."""
from pathlib import Path
import subprocess
import tempfile

text = next((Path(__file__).resolve().parent/"source").rglob("FlexDR_maze.cpp")).read_text()
start = text.index("if (router_cfg_->OR_SEED != -1 && rerouteNets.size() >= 2)")
snippet = text[start:text.index("\n  }\n  return true;",start)]
program = r"""
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
struct Settings {int OR_SEED; double OR_K;};
int main() {
  Settings cfg{17,0.05};
  auto router_cfg_ = &cfg;
  for (unsigned n : {0, 1, 19, 20, 21, 100}) {
    std::vector<int> rerouteNets(n);
    std::iota(rerouteNets.begin(),rerouteNets.end(),0);
    auto original = rerouteNets;
    INSERT
    if (!std::is_permutation(original.begin(), original.end(), rerouteNets.begin())) return 1;
    if ((n < 20 && rerouteNets != original) || (n == 20 && rerouteNets == original)) return 2;
    std::cout << n << " nets, changed=" << (rerouteNets != original) << '\n';
  }
}
""".replace("INSERT",snippet)
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp)/"check"
    subprocess.run(["c++","-std=c++17","-x","c++","-","-o",str(exe)],input=program,text=True,check=True)
    subprocess.run([str(exe)],check=True)
