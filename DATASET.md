# Dataset

SurfaceCheck uses [KolektorSDD2 from ViCoS Lab](https://www.vicos.si/resources/kolektorsdd2/). The images were supplied and annotated by Kolektor Group d.o.o. They show industrial surfaces under controlled capture conditions.

The official release contains 3,335 images, around 230 × 630 pixels:

| Partition | Normal | Defective |
| --- | ---: | ---: |
| Official training | 2,085 | 246 |
| Official test | 894 | 110 |

Masks identify visible defects. A nonempty mask supplies the image-level defect label.

## License and attribution

The publisher lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): attribution, noncommercial use, and share-alike conditions apply. This project is an educational, noncommercial portfolio demonstration. Commercial use requires separate permission from the rights holder. Check the publisher's current terms before each new use.

Cite Jakob Božič, Domen Tabernik, and Danijel Skočaj, “Mixed supervision for surface-defect detection: from weakly to fully supervised learning,” Computers in Industry, 2021. Credit Kolektor Group and ViCoS Lab. The model release carries this attribution separately from the source-code license.

## Authorized download

No Kaggle token or registration is needed for the publisher's public link. In the GitHub Codespace:

```bash
python -m scripts.download_data
```

The downloader follows the link on the official page, accepts only HTTPS hosts under vicos.si, checks archive paths and size limits, validates images and masks, and checks the published counts. It records the archive digest and actual compressed size in data/ksdd2/provenance.json. Size is measured at download time rather than guessed here.

The downloaded source contains train/ and test/ folders with PNG images and corresponding _GT.png masks. The script normalizes these to:

```text
data/ksdd2/
  provenance.json
  surface/
    train/{good,defect}/*.png
    test/{good,defect}/*.png
    ground_truth/{train,test}/*_mask.png
```

Data, masks, uploads, caches, and model weights are ignored by Git. GitHub contains the source link, downloader, provenance instructions, and evaluation code. No dataset images are bundled in the repository or app.

## Split policy

The official test partition stays locked. The official training partition is divided into fit and validation sets with stratified grouping, seed 42. Exact and close perceptual matches share a group. Training groups that overlap the official test partition are excluded.

This check cannot establish that every photograph comes from a different physical item; the release does not provide a complete production-item grouping map. Review the saved manifest and this limitation when interpreting results. Counts and class balance after grouping are recorded in artifacts/split.json.

The archive also contains noncanonical copy-named PNGs. Only numeric image IDs and their exact _GT masks are accepted; copied images and mask copies cannot become model inputs. The published class counts must still match.
