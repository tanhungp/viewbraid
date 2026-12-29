# Research inputs

CHIRLA by Bessie Dominguez-Dager, Felix Escalona, Francisco Gomez-Donoso and
Miguel Cazorla, University of Alicante. The [release](https://doi.org/10.57760/sciencedb.20543)
uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [paper](https://doi.org/10.1038/s41597-025-06425-3),
[author repository](https://github.com/bdager/CHIRLA) and
[dataset card](https://huggingface.co/datasets/bdager/CHIRLA).
Adaptations include temporal sampling, crop perturbation, detection, linking,
association modelling and evaluation. No endorsement is implied.

This study uses only the intended consented research benchmark. The sample
includes 22 individuals in one setting and cannot establish generalization
or demographic fairness. The card excludes nonconsensual monitoring.
Anonymous benchmark numbers do not make images or features anonymous.

[Input manifests](../src/mtmc/manifests/) ship with the Python package.
The baseline pins 76 artifacts, including the inventory, public research data
and Intel Open Model Zoo inputs. See [component notices](../docs/handover/notices.md)
for code, models and data. Nothing downloads during installation or unit tests
except the declared packages. Keep the cache private and outside Git.
