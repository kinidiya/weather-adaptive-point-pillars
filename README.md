# Weather-adaptive detection on BDD100K

The dataset images are not in this repository. They stay on the machine that downloaded them.

`Dataset/raw/` holds the BDD100K files locally:

- `bdd100k_images_100k.zip` is the 5.3 GB image archive
- `labels_2018/` holds the unpacked detection labels, including weather, scene, and time of day

`RT-DETR/samples/` holds validation frames extracted from that archive for inference. `RT-DETR/weights/rtdetr-l.pt` is the pretrained checkpoint. Git ignores `Dataset/raw/`, `*.zip`, `*.pt`, and `RT-DETR/samples/`, so none of those are pushed.

The only images in the repo are the annotated RT-DETR examples in `results/rtdetr/examples/`. Those are result pictures, not the dataset.

The shared evaluation list is `Dataset/subsets/shared_val.csv`: 1,600 validation images, 400 each of nighttime, rainy, clear, and other, sampled with seed 535. `Dataset/subsets/all_val.csv` lists every validation image that has a defined condition. The project goal and the build steps are in `plan.txt` and `roadmap.txt`.
