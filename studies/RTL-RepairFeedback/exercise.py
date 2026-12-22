"""Oracle checks, then optional simulation of two fixed, local RTL fixtures."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import oracles


def simulation(task,vectors):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        print("Icarus not found. Skipped optional simulation.")
        return
    width,hexdata=oracles._vectors_hex_str(task,vectors)
    bench=oracles.mk_testbench(task,"vectors.hex",width,len(vectors))
    source="""module crc8_16(input wire [15:0] a,output reg [7:0] y);
    integer j;
    always @* begin
        y = 8'h00;
        for (j=15;j>=0;j=j-1)
            y = (y << 1) ^ ((a[j] ^ y[7]) ? 8'h07 : 8'h00);
    end
endmodule
"""
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/"vectors.hex").write_text(hexdata)
        (root/"tb.sv").write_text(bench)
        for ok in (True,False):
            (root/"dut.sv").write_text(source if ok else source.replace("8'h07","8'h06"))
            subprocess.run(["iverilog","-g2012","-s","tb","-o","sim","tb.sv","dut.sv"],
                           cwd=root,timeout=20,check=True)
            result=subprocess.run(["vvp","sim"],cwd=root,capture_output=True,text=True,timeout=20)
            assert (result.returncode==0)==ok
            assert ("PASS" in result.stdout.splitlines() if ok else "FAIL i=1 " in result.stdout)
    print("Icarus: expected success and expected failure on fixed CRC fixtures.")


def main():
    cases={task.name:task for task in oracles.tasks()}
    bcd=cases["bcd_add8"]
    v=oracles.gen_vectors(bcd)
    assert len(v)==65536 and sum(out["valid"] for _,out in v)==10000
    assert bcd.oracle(dict(a=0x91,b=0x16))==dict(valid=1,carry=1,y=7)
    assert bcd.oracle(dict(a=0xf,b=0))==dict(valid=0,carry=0,y=0)
    del v
    alu=cases["alu8_flags"]
    assert alu.oracle(dict(a=127,b=1,op=0))==dict(y=128,cf=0,vf=1,zf=0,nf=1)
    assert alu.oracle(dict(a=2,b=3,op=1))==dict(y=255,cf=1,vf=0,zf=0,nf=1)
    v=oracles.sample_vectors(alu,n=4096,seed=37)
    assert len({oracles._ce_key(alu,ins) for ins,_ in v})==4096
    crc=cases["crc8_16"]
    v=oracles.gen_vectors(crc)
    assert len(v)==65536 and v[1]==({"a":1},{"y":7})
    print("ALU, packed decimal and CRC oracle checks passed.")
    simulation(crc,v)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main()
