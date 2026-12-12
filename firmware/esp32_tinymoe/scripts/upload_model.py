# PlatformIO extra script: adds an "upload_model" target that flashes
# ../../artifacts/tinymoe/core.bin into the "model" partition (0x190000).
#   pio run -t upload_model
Import("env")
import os

MODEL_OFFSET = "0x190000"
core = os.path.normpath(os.path.join(env.subst("$PROJECT_DIR"), "..", "..", "artifacts", "tinymoe", "core.bin"))
core = os.environ.get("TINYMOE_CORE", core)   # another export, such as research/cardmoe/board_export.py's


def upload_model(source, target, env):
    if not os.path.isfile(core):
        print(core + " not found: run research/tinymoe/export.py first")
        env.Exit(1)
    env.AutodetectUploadPort()
    cmd = ('"$UPLOADER" --chip esp32s3 --port "$UPLOAD_PORT" --baud 921600 '
           'write_flash %s "%s"' % (MODEL_OFFSET, core))
    return env.Execute(env.VerboseAction(cmd, "Flashing core.bin to " + MODEL_OFFSET))


env.AddCustomTarget("upload_model", None, upload_model,
                    title="Upload model", description="Flash core.bin to the model partition")
