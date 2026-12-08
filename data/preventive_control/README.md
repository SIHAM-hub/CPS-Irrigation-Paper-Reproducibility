# Original P5 preventive-control analysis

This directory contains the two arms reported in the article, extracted from a larger experimental campaign.
The shared comparison uses 60 paired seeds (880000-880059), two zones (Z1 and Z2), a 12-hour horizon and a 300-second decision period.
The retained variants are P5_ORIGINAL and ABLATION_NO_PREVENTION.
The original three-arm campaign is not redistributed in full. The no-treatment arm retains its original detection configuration.
The archived results and figure-generation script support offline analytical reproduction. Independent simulation replay of this specific campaign has not been verified with the released engine.

The distributed CSV files are column-selected extracts of the two article-reported arms. Private detection diagnostics are omitted; the retained values and Figure 13 audit outcomes were checked against the archived inputs. The audit hash refers to the distributed trace file. The internal scenario identifier is retained for provenance.
