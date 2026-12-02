from zoedepth.utils.config import get_config
from zoedepth.data.ms2thermal import MS2DataLoader

def main():
    config = get_config("zoedepth_rgbt", "train", "ms2thermal")

    config["distributed"] = False
    config["batch_size"] = 1
    config["workers"] = 4

    config["data_path"] = "./data/ms2thermal"
    config["split_path"] = "./data/ms2thermal"

    print("data_path =", config["data_path"])
    print("split_path =", config["split_path"])
    print("workers =", config["workers"])

    loader = MS2DataLoader(config=config, mode="train", modality="td").data
    print("loader built ok, len =", len(loader))

    for i, batch in enumerate(loader):
        print("batch keys =", batch.keys())
        print("image shape =", batch["image"].shape)
        print("depth shape =", batch["depth"].shape)
        print("mask shape =", batch["mask"].shape)
        print("image_path =", batch["image_path"][0])
        print("depth_path =", batch["depth_path"][0])
        break

if __name__ == "__main__":
    main()