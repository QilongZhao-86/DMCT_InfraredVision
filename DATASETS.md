# Datasets and split protocol by task

Dataset pixels, labels, and masks are not bundled in this repository. Obtain
each dataset from its official provider and follow the provider's terms.

| Task | Dataset setup in this repository |
|:--|:--|
| Infrared image enhancement | DEAL-PAMI config templates use relative example locations under `tasks/infrared_image_enhancement/DEAL_PAMI/data/` (including HM-TIR and M3FD-style directories). Edit `configs/sr.yaml` and `configs/sr_test.yaml` for the paired reference/degraded images available to you. |
| Depth estimation | MonoTher-Depth references MS2 thermal data and Vivid Outdoor data. Code and text split lists are in `tasks/depth_estimation/code/`; dataset pixels and refined depth maps must be obtained from the cited providers/project page. |
| Small-target detection | `DATA_ROOT` must contain canonical dataset directories with `images/` and `masks/`. NUDT-SIRST and IRSTD-1K also use provider lists at `set_configs/<dataset>/train.txt` and `test.txt`. SKY's upstream lists are included under `tasks/small_target_detection/code/reproducibility/IRSTDID-SKY/`. |
| Semantic segmentation | The paper reports FMB results. FMB image data and a segmentation split manifest are not bundled here. Follow the dataset provider's protocol when supplying the data. |

## Small-target detection splits

The included SKY protocol uses the upstream 402-ID training list and 98-ID
official test list. A seed-2727 holdout reserves 60 IDs from the official
training list for internal validation, leaving 342 training IDs. The official
test IDs are reserved for final evaluation after checkpoint selection.

NUDT-SIRST and IRSTD-1K include the fixed archived train/validation IDs. Their
official test ID lists are supplied with the respective dataset packages.
Evaluate each checkpoint against its matching dataset list and protocol; do
not tune with test-set metrics. See [`tasks/small_target_detection/code/reproducibility/README.md`](tasks/small_target_detection/code/reproducibility/README.md)
for the scope of the included split manifests.
