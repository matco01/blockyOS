#!/usr/bin/env bash
# blockyOS installer. Run as root on a fresh Ubuntu/Debian server (or in WSL for dev):
#   sudo ./scripts/install.sh
# Safe to re-run: every step checks whether it's already done.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX=/opt/blocky
LLAMA_SRC=/home/blocky/llama.cpp

[[ $EUID -eq 0 ]] || { echo "Run with sudo"; exit 1; }

echo "==> User and folders"
id blocky >/dev/null 2>&1 || useradd -m -s /bin/bash blocky
# Everything the service (user blocky) writes: besides models and data, engine builds and Hugging Face checkpoints.
mkdir -p "$PREFIX/models" "$PREFIX/data" "$PREFIX/engines" "$PREFIX/hf" "$PREFIX/pdks" "$PREFIX/eda" "$PREFIX/eda-va" /etc/blocky
# On the device the code is copied here; in WSL dev it's a link to the Windows folder.
[[ -e "$PREFIX/app" ]] || ln -s "$REPO_DIR" "$PREFIX/app"
chown -R blocky:blocky "$PREFIX/models" "$PREFIX/data" "$PREFIX/engines" "$PREFIX/hf" "$PREFIX/pdks" "$PREFIX/eda" "$PREFIX/eda-va"

echo "==> System packages"
# bubblewrap = sandbox for running model-written code in the coding tests (no network, read-only).
# python3-numpy: used by HumanEval+/MBPP+ test scripts inside the sandbox.
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cmake git curl python3-venv libcurl4-openssl-dev bubblewrap python3-numpy ngspice yosys iverilog >/dev/null

echo "==> llama.cpp"
if [[ ! -x "$PREFIX/llama.cpp/bin/llama-server" ]]; then
  [[ -d "$LLAMA_SRC" ]] || sudo -u blocky git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
  # The programs look for their libraries next to themselves ($ORIGIN) and nowhere else: not in this build tree,
  # and not in the current folder (a build-tree search path ends with an empty entry, which means exactly that).
  CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON -DGGML_RPC=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN')
  if command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH=/usr/local/cuda/bin:$PATH
    # 61 = GTX 10xx (Pascal), 75 = RTX 20xx, 86 = RTX 30xx, 89 = RTX 40xx
    CMAKE_ARGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${BLOCKY_CUDA_ARCHS:-61;75;86;89}")
    echo "    building with CUDA"
  else
    echo "    no CUDA toolkit found, building CPU-only"
  fi
  sudo -u blocky env PATH="$PATH" cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" "${CMAKE_ARGS[@]}" >/dev/null
  sudo -u blocky env PATH="$PATH" cmake --build "$LLAMA_SRC/build" --config Release -j"$(nproc)" --target llama-server llama-bench llama-perplexity llama-quantize llama-batched-bench llama-imatrix
  # The RPC worker (optional, for multi-machine runs). llama.cpp renamed it rpc-server -> ggml-rpc-server.
  for rpc in ggml-rpc-server rpc-server; do
    sudo -u blocky env PATH="$PATH" cmake --build "$LLAMA_SRC/build" --config Release -j"$(nproc)" --target "$rpc" >/dev/null 2>&1 && break
  done || echo "    note: llama.cpp's RPC worker didn't build; multi-machine runs need it (everything else works)"
  # Copy the server, benchmark tool and their shared libraries.
  mkdir -p "$PREFIX/llama.cpp/bin"
  # --remove-destination replaces files instead of overwriting them in place: a running
  # llama-server keeps its old copies (overwriting a loaded library in place crashes it).
  cp -a --remove-destination "$LLAMA_SRC/build/bin/." "$PREFIX/llama.cpp/bin/"
fi

echo "==> Python environment"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' || {
  echo "Blocky needs Python 3.12 or newer (found $(python3 --version 2>&1)). Use Ubuntu 24.04 or install a newer python3." >&2
  exit 1
}
[[ -d "$PREFIX/venv" ]] || python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/pip" install -q -r "$REPO_DIR/backend/requirements.txt"

echo "==> SkyWater sky130 process kit (Chip Studio's silicon, synthesis and accelerator levels; about 1 GB, skipped if offline)"
# The primitive devices (sky130_fd_pr: transistor models for ngspice) and the high-density standard cells
# (sky130_fd_sc_hd: liberty timing, cell models and layouts for Yosys), and the SRAM macros (sky130_sram_macros, OpenRAM:
# real memories for chip experiments). Pinned version, open (Apache 2.0).
SKY130_VERSION=c6d73a35f524070e85faff4a6a9eef49553ebc2b
if [[ ! -d "$PREFIX/pdks/sky130A/libs.ref/sky130_sram_macros" ]]; then
  "$PREFIX/venv/bin/pip" install -q volare \
    && "$PREFIX/venv/bin/volare" enable --pdk sky130 --pdk-root "$PREFIX/pdks" "$SKY130_VERSION" -l sky130_fd_pr -l sky130_fd_sc_hd -l sky130_sram_macros >/dev/null \
    && chown -R blocky:blocky "$PREFIX/pdks" \
    || echo "    (sky130 not installed: the silicon level will say how to add it later)"
fi

echo "==> ASAP7 7 nm FinFET predictive kit (Chip Studio at 7 nm; about 50 MB, skipped if offline)"
# Arizona State University and Arm's predictive process (BSD): cell libraries (regular threshold, typical corner), cell and
# technology layouts and flow settings from the OpenROAD flow scripts, cell Verilog models from ASU's cell repository.
# Pinned commits.
ASAP7_ORFS=58710a4b342a6f8b3e4b1a87b51def0e2121bcc6
ASAP7_CELLS=97f13d43256d3c43e76688d90e6d4f708669351c
A7="$PREFIX/pdks/asap7"
if [[ ! -f "$A7/lib/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib" ]]; then
  ( set -e
    mkdir -p "$A7/lef" "$A7/lib" "$A7/verilog" "$A7/openroad/pdn"
    P="https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/$ASAP7_ORFS/flow/platforms/asap7"
    C="https://raw.githubusercontent.com/The-OpenROAD-Project/asap7sc7p5t_28/$ASAP7_CELLS"
    for f in lef/asap7_tech_1x_201209.lef lef/asap7sc7p5t_28_R_1x_220121a.lef              lib/NLDM/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz              lib/NLDM/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz lib/NLDM/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz              lib/NLDM/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib openRoad/make_tracks.tcl openRoad/tapcell.tcl              openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl openRoad/pdn/global_connect.tcl setRC.tcl README.md; do
      out="$A7/$(echo "$f" | sed 's#^lib/NLDM/#lib/#; s#^openRoad/#openroad/#')"
      curl -fsSL -o "$out" "$P/$f"
    done
    for g in AO_RVT_TT_201020 INVBUF_RVT_TT_201020 OA_RVT_TT_201020 SIMPLE_RVT_TT_201020 SEQ_RVT_TT_220101; do
      curl -fsSL -o "$A7/verilog/asap7sc7p5t_$g.v" "$C/Verilog/asap7sc7p5t_$g.v"
    done
    curl -fsSL -o "$A7/LICENSE" "$C/LICENSE"
    echo "orfs $ASAP7_ORFS cells $ASAP7_CELLS" > "$A7/VERSION"
    gunzip -f "$A7"/lib/*.gz
    chown -R blocky:blocky "$A7"
  ) || echo "    (ASAP7 not installed: Chip Studio works at 130 nm; rerun the installer to add 7 nm)"
fi

echo "==> 7 nm transistors and memories (ASAP7 models and SRAM banks, OpenVAF, BSIM-CMG; skipped if offline)"
# ASAP7's BSIM-CMG transistor models, its extracted cell netlists (to validate the models against the cell library) and
# its generated SRAM banks; OpenVAF-Reloaded (compiles Verilog-A device models for ngspice) and Berkeley's BSIM-CMG
# Verilog-A source. Pinned versions.
ASAP7_PDK=58d72c9d291e186a77468586ab0c43d8a21eda6a
ASAP7_SRAM=522eeccbccefcd66e61893fa1059df24d95e9f86
VA_MODELS=bae7b09f6c423cad8564a220151d894619e30d1b
OPENVAF=openvaf-reloaded-osdi_0.4-153-g2e066436-linux_x64.tar.gz
VA="$PREFIX/eda-va"
if [[ -d "$A7/lib" && ! -f "$VA/bsimcmg.osdi" ]]; then
  ( set -e
    mkdir -p "$A7/models" "$A7/spice" "$A7/sram/lib" "$A7/sram/lef" "$VA/bsimcmg" "$VA/openvaf"
    curl -fsSL -o "$A7/models/7nm_TT_160803.pm" "https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_pdk_r1p7/$ASAP7_PDK/models/hspice/7nm_TT_160803.pm"
    curl -fsSL -o "$A7/spice/asap7sc7p5t_28_R.sp" "https://raw.githubusercontent.com/The-OpenROAD-Project/asap7sc7p5t_28/$ASAP7_CELLS/CDL/xAct3D_extracted/asap7sc7p5t_28_R.sp"
    B="https://raw.githubusercontent.com/The-OpenROAD-Project/asap7_sram_0p0/$ASAP7_SRAM/generated"
    for r in 64 128 256; do for w in 16 32 64; do n="srambank_${r}x4x${w}_6t122"
      curl -fsSL -o "$A7/sram/lib/$n.lib" "$B/LIB/$n.lib"; curl -fsSL -o "$A7/sram/lef/$n.lef" "$B/LEF/$n.lef"; done; done
    curl -fsSL -o "$VA/openvaf.tar.gz" "https://fides.fe.uni-lj.si/openvaf/download/$OPENVAF"
    tar -xzf "$VA/openvaf.tar.gz" -C "$VA/openvaf" && rm "$VA/openvaf.tar.gz"
    V="https://raw.githubusercontent.com/dwarning/VA-Models/$VA_MODELS/code/bsimcmg/vacode"
    for f in Changelog LICENSE.txt bsimcmg.va bsimcmg_body.include bsimcmg_checking.include bsimcmg_initialization.include              bsimcmg_macros.include bsimcmg_noise.include bsimcmg_parameters.include bsimcmg_variables.include constants.vams disciplines.vams; do
      curl -fsSL -o "$VA/bsimcmg/$f" "$V/$f"
    done
    (cd "$VA/bsimcmg" && "$VA/openvaf/openvaf-r" bsimcmg.va -o "$VA/bsimcmg.osdi" >/dev/null)
    echo "pdk $ASAP7_PDK sram $ASAP7_SRAM va-models $VA_MODELS openvaf $OPENVAF" >> "$A7/VERSION"
    chown -R blocky:blocky "$A7" "$VA"
  ) || echo "    (7 nm transistor simulation not installed: 7 nm memories fall back to textbook values)"
fi

echo "==> OpenROAD and Yosys (Chip Studio's real layouts and synthesis; skipped if offline)"
# OpenROAD isn't packaged for Ubuntu, and its prebuilt releases target older versions; Ubuntu 24.04's Yosys (0.33) lacks
# options the synthesis script uses. Both from the conda-eda builds (litex-hub), installed with micromamba into their own
# folder, apart from the system. Blocky prefers this Yosys over the system's.
MM="$PREFIX/eda-bin/bin/micromamba"
if [[ ! -x "$PREFIX/eda/bin/openroad" || ! -x "$PREFIX/eda/bin/yosys" ]]; then
  mkdir -p "$PREFIX/eda-bin"
  { [[ -x "$MM" ]] || { curl -fsSL -o "$PREFIX/eda-bin/micromamba.tar.bz2" https://micro.mamba.pm/api/micromamba/linux-64/latest \
      && tar -xjf "$PREFIX/eda-bin/micromamba.tar.bz2" -C "$PREFIX/eda-bin" bin/micromamba; }; } \
    && { if [[ -d "$PREFIX/eda/conda-meta" ]]; then op=install; else op=create; fi
         MAMBA_ROOT_PREFIX="$PREFIX/eda-bin/root" "$MM" "$op" -y -q -p "$PREFIX/eda" -c litex-hub -c conda-forge openroad yosys >/dev/null; } \
    && MAMBA_ROOT_PREFIX="$PREFIX/eda-bin/root" "$MM" clean -y -q -a >/dev/null \
    && chown -R blocky:blocky "$PREFIX/eda" \
    || echo "    (OpenROAD or Yosys not installed: the layout and synthesis levels will say how to add them later)"
fi

echo "==> ngspice with OSDI (Chip Studio's 7 nm transistors; a few minutes to build, skipped if offline)"
# The 7 nm transistors are BSIM-CMG compiled by OpenVAF into an OSDI plugin, which needs ngspice 44 or newer built with
# OSDI. Ubuntu's package is older and built without it, and conda-forge's is older still: built from the release source
# into its own folder. Blocky prefers it over the system's ngspice.
NGSPICE_VERSION=47
if [[ ! -x "$PREFIX/ngspice/bin/ngspice" ]]; then
  ( set -e
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq bison flex libreadline-dev >/dev/null
    W=$(mktemp -d)
    trap 'rm -rf "$W"' EXIT
    # SourceForge moves a release to old-releases when the next one comes out.
    R=https://downloads.sourceforge.net/project/ngspice/ng-spice-rework
    curl -fsSL -o "$W/ngspice.tar.gz" "$R/$NGSPICE_VERSION/ngspice-$NGSPICE_VERSION.tar.gz" \
      || curl -fsSL -o "$W/ngspice.tar.gz" "$R/old-releases/$NGSPICE_VERSION/ngspice-$NGSPICE_VERSION.tar.gz"
    tar -xzf "$W/ngspice.tar.gz" -C "$W"
    cd "$W/ngspice-$NGSPICE_VERSION"
    ./configure -q --prefix="$PREFIX/ngspice" --with-x=no --with-readline=yes --enable-osdi --enable-openmp --disable-debug >/dev/null
    make -s -j"$(nproc)" >/dev/null 2>&1
    make -s install >/dev/null
    chown -R blocky:blocky "$PREFIX/ngspice"
  ) || echo "    (ngspice with OSDI not built: 7 nm transistor simulation stays off; everything else uses the system ngspice)"
fi

echo "==> Permissions"
# The web app may start/stop/restart the model server (for model switching and
# benchmarks) and read its log. Nothing else.
# GPU clock lock for low-noise experiments (opt-in per experiment). A tiny helper accepts only "lock <MHz>" or "reset",
# so the service account can't use nvidia-smi to change anything else.
cat > /usr/local/sbin/blocky-gpu-clocks <<'EOF'
#!/bin/bash
set -euo pipefail
# Fixed locations only (never PATH, this runs as root): the driver package's, and WSL's.
SMI=
for p in /usr/bin/nvidia-smi /usr/lib/wsl/lib/nvidia-smi; do [[ -x "$p" ]] && { SMI=$p; break; }; done
[[ -n "$SMI" ]] || { echo "nvidia-smi not found" >&2; exit 3; }
case "${1:-}" in
  lock)  [[ "${2:-}" =~ ^[0-9]{3,4}$ ]] || { echo "usage: blocky-gpu-clocks lock <MHz>" >&2; exit 2; }
         exec "$SMI" -lgc "$2,$2" ;;
  reset) exec "$SMI" -rgc ;;
  *)     echo "usage: blocky-gpu-clocks lock <MHz> | reset" >&2; exit 2 ;;
esac
EOF
chown root:root /usr/local/sbin/blocky-gpu-clocks
chmod 755 /usr/local/sbin/blocky-gpu-clocks
cat > /etc/sudoers.d/blocky-services <<'EOF'
blocky ALL=(root) NOPASSWD: /usr/bin/systemctl start blocky-llm, /usr/bin/systemctl stop blocky-llm, /usr/bin/systemctl restart blocky-llm, /usr/local/sbin/blocky-gpu-clocks
EOF
chmod 440 /etc/sudoers.d/blocky-services
visudo -cf /etc/sudoers.d/blocky-services >/dev/null
usermod -aG systemd-journal blocky

echo "==> Services"
[[ -f /etc/blocky/blocky.env ]] || cat > /etc/blocky/blocky.env <<'EOF'
# blockyOS settings. Restart services after editing:
#   sudo systemctl restart blocky-llm blocky-web
# BLOCKY_MODEL=/opt/blocky/models/your-model.gguf
# BLOCKY_CTX=8192
# BLOCKY_MAX_VRAM_MB=4096    # simulate a smaller GPU
EOF
cp "$REPO_DIR"/scripts/systemd/*.service /etc/systemd/system/
chmod +x "$REPO_DIR/scripts/start-llm.sh" 2>/dev/null || true
systemctl daemon-reload
systemctl enable --now blocky-llm blocky-web
systemctl restart blocky-llm blocky-web

echo
echo "Done. Open http://localhost:8000"
