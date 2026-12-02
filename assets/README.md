# 本地星表与数据来源

`hipparcos_v6p2.csv` 由下载脚本生成，文件保存在本地 `assets/`。它来自 CDS/VizieR I/239 主表，包含有位置和 Johnson V 星等且 V ≤ 6.2 的 6,279 个源。坐标为 ICRS，位置历元 J1991.25，编号采用 HIP。CDS 将 I/239 数据标为 CC BY-NC 3.0 IGO。 [I/239 目录和许可](https://cdsarc.cds.unistra.fr/viz-bin/Cat?cat=I%2F239)

```bash
python utils/download_catalog.py hip --max-mag 6.2 --output assets/hipparcos_v6p2.csv
python utils/download_catalog.py sao --max-mag 6.2 --output assets/sao.csv
```

SAO 下载器使用 CDS/VizieR I/131A 主表的 J2000 坐标、SAO 编号和表中 V 星等。删除记录和无星等记录会跳过。相同阈值下实测输出 6,283 个源。旧版笛卡尔 SAO CSV 使用其原有 `HR` 编号，配置中的 `catalog.namespace` 应对应文件所用编号体系。

[CDS/VizieR Hipparcos I/239](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=I%2F239) · [CDS/VizieR SAO I/131A](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=I%2F131A)
