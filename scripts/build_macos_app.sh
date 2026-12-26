#!/usr/bin/env bash
set -euo pipefail

# Builds a double-clickable macOS application bundle: Aura.app
# Usage:
#   bash scripts/build_macos_app.sh            # creates ./Aura.app
#   bash scripts/build_macos_app.sh --install  # also copies to /Applications/Aura.app

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="Aura"
APP_BUNDLE="${ROOT_DIR}/${APP_NAME}.app"
CONTENTS="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS}/MacOS"
RESOURCES_DIR="${CONTENTS}/Resources"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Error: ${PYTHON_BIN} not found. Create the venv and run 'pip install -r requirements.txt' first." >&2
  exit 1
fi

rm -rf "${APP_BUNDLE}"
mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"

# Generate a glowing Aura Orb app icon (.icns) using Pillow + macOS iconutil
ICONSET_DIR="$(mktemp -d)/Aura.iconset"
mkdir -p "${ICONSET_DIR}"
PYTHONPATH="${ROOT_DIR}" "${PYTHON_BIN}" - <<PY
from pathlib import Path
from PIL import Image, ImageDraw
from aura.desktop import render_orb_frame

out = Path("${ICONSET_DIR}")
def make_icon(sz: int) -> Image.Image:
    base = Image.new("RGBA", (sz, sz), (14, 18, 28, 255))
    mask = Image.new("L", (sz, sz), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, sz - 1, sz - 1), radius=int(sz * 0.22), fill=255)
    orb = render_orb_frame(int(sz * 0.78), "listening", 0.8, bg_hex="#0E121C").convert("RGBA")
    offset = (sz - orb.width) // 2
    base.paste(orb, (offset, offset), orb)
    result = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    result.paste(base, (0, 0), mask)
    return result

for s in (16, 32, 128, 256, 512):
    make_icon(s).save(out / f"icon_{s}x{s}.png")
    make_icon(s * 2).save(out / f"icon_{s}x{s}@2x.png")
PY

if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns "${ICONSET_DIR}" -o "${RESOURCES_DIR}/Aura.icns" || true
fi
rm -rf "$(dirname "${ICONSET_DIR}")"

cat > "${CONTENTS}/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIdentifier</key>
  <string>com.navneeth.aura.desktop</string>
  <key>CFBundleVersion</key>
  <string>0.1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundleExecutable</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleIconFile</key>
  <string>Aura</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Aura listens for your voice commands and the "Hey Aura" wake phrase.</string>
  <key>NSScreenCaptureUsageDescription</key>
  <string>Aura inspects your screen so it can execute your requested desktop actions.</string>
  <key>NSAppleEventsUsageDescription</key>
  <string>Aura manages window focus and minimizing between sequential desktop tasks.</string>
</dict>
</plist>
EOF

cat > "${MACOS_DIR}/${APP_NAME}" <<EOF
#!/usr/bin/env bash
cd "${ROOT_DIR}"
exec "${PYTHON_BIN}" -m aura.desktop "\$@"
EOF
chmod +x "${MACOS_DIR}/${APP_NAME}"

echo "Built ${APP_BUNDLE}"
if [[ "${1:-}" == "--install" ]]; then
  rm -rf "/Applications/${APP_NAME}.app"
  cp -R "${APP_BUNDLE}" "/Applications/${APP_NAME}.app"
  echo "Installed /Applications/${APP_NAME}.app (you can now launch Aura from Spotlight or the Dock)."
fi
