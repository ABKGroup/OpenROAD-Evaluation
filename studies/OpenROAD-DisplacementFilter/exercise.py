"""Compare both archived C++ predicates. This is not a full OpenROAD search."""
from pathlib import Path
import subprocess
import tempfile


def main():
    folder = Path(__file__).resolve().parent/"source"
    source = next((folder/"after").rglob("detailed_random.cxx")).read_text()
    manager = next((folder/"manager").rglob("detailed_manager.cxx")).read_text()
    interface = next((folder/"manager").rglob("detailed_manager.h")).read_text()
    start = source.index("const DbuY target_y")
    snippet = source[start:source.index("int sj = -1;", start)]
    later = manager[manager.index("const DbuY dy = abs(newBottom"):manager.index("// commit move and add to journal",
                                                                    manager.index("const DbuY dy = abs(newBottom"))]
    # Check the two single-row branches and both swap branches, not the multi-row overload.
    generate = source[source.index("bool RandomGenerator::generate"):start]
    move = manager[manager.index("bool DetailedMgr::tryMove1"):manager.index("bool DetailedMgr::tryMove3")]
    swap = manager[manager.index("bool DetailedMgr::trySwap1"):manager.index("void DetailedMgr::clearMoveList")]
    if not (generate.index("spanned_i != 1") < generate.index("const int rel_x") < generate.index("const int rel_y")
            < generate.index("yj = arch_->getRow(rj)->getBottom().v;")
            and "getMaxDisplacementY() const { return maxDispY_; }" in interface
            and move.count("yj = arch_->getRow(rj)->getBottom();")==2
            and move.count("addToMoveList(ndi, ndi->getLeft(), ndi->getBottom(), si, xj, yj, sj)")==6
            and "arch_->getCellHeightInRows(ndj) != 1" in swap
            and swap.count("const DbuY y2 = ndj->getBottom();")==2
            and swap.count("addToMoveList(ndi, x1, y1, si, xj, y2, sj)")==2):
        raise RuntimeError("Reinspect target coordinates, height and displacement paths.")
    program = r"""
#include <cmath>
#include <cstdlib>
#include <iostream>
using DbuY = int;
using DbuX = int;
struct Node {
  int bottom;
  int getOrigBottom() const { return bottom; }
  int getOrigLeft() const { return 0; }
};
struct Mgr { int bound; int getMaxDisplacementY() const { return bound; } };
bool passes(Node *ndi, int maxDispY_, int newBottom, int newLeft=0) {
    const int maxDispX_ = 0;
    LATER
    return true;
}
int main() {
  Node cell{};
  Mgr manager{};
  Node *ndi = &cell;
  Mgr *mgr_ = &manager;
  int offered = 0, forwarded = 0, feasible = 0, missed = 0, extra = 0;
  int edges = 0, unaligned = 0;
  for (int orig = -20; orig <= 20; orig++) {
    cell.bottom = orig;
    for (int limit = 0; limit <= 12; limit++) {
      manager.bound = limit;
      for (int half = -60; half <= 60; ++half) {
        const double yj = half / 2.0;
        offered++;
        const int row = int(std::round(yj));
        bool valid = passes(ndi, limit, row);
        if (valid != (row >= orig - limit && row <= orig + limit)) return 1;
        if (valid && abs(row - orig)==limit) edges++;
        if (!valid && passes(ndi, limit, row+1)) unaligned++;
        if (passes(ndi, limit, row, 1)) return 2;
        if (valid) { feasible++; missed++; }
        // Inserted directly from the included OpenROAD source:
        INSERT
        forwarded++;
        if (valid) { missed--; } else { extra++; }
      }
    }
  }
  std::cout << offered << ' ' << forwarded << ' ' << feasible << ' ' << missed << ' ' << extra
            << ' ' << edges << ' ' << unaligned << '\n';
}
""".replace("INSERT",snippet).replace("LATER",later)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"check"
        subprocess.run(["c++","-std=c++17","-x","c++","-","-o",str(exe)],input=program,text=True,check=True)
        for flag in (None,"0","1","10"):
            env = {} if flag is None else {"DPL_FAST_DISPLACEMENT_PREFILTER":flag}
            out = subprocess.check_output([str(exe)],text=True,env=env)
            offered,forwarded,feasible,missed,extra,edges,unaligned = map(int,out.split())
            if not edges or not unaligned or missed or forwarded != (feasible if flag=="1" else offered):
                raise RuntimeError(out)
            print(f"Flag {flag}: {forwarded}/{offered} forwarded, {missed} feasible moves lost; {extra} outside bound.")
        print(f"{edges} at the limit. Negative control: {unaligned} disagreement cases if the swap partner's "
              "bottom is one unit above the row. Synthetic inputs; no journal or placement simulation.")


if __name__ == "__main__":
    main()
