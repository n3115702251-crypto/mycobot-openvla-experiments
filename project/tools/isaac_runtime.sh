#!/usr/bin/env bash
# AutoDL runs Kit without a display. Use the host driver's tested headless Vulkan entry.
if [[ -z "${VK_DRIVER_FILES:-}" && -z "${VK_ICD_FILENAMES:-}" ]]; then
    export VK_ICD_FILENAMES="$root/configs/nvidia-headless-vulkan-icd.json"
fi
if (( EUID == 0 )); then
    export OMNI_KIT_ALLOW_ROOT=1
fi
