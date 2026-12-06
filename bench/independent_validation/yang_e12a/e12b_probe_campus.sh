#!/bin/bash
# One-minute PepQuery probe: prints "open" if the PepQueryDB bucket serves this box, "403" if it refuses.
export PATH=$HOME/miniconda3/envs/pepquery/bin:$PATH
cd /media/tansel/SSDExtea/e12
timeout 60 java -Xmx4g -jar pepquery-2.0.2/pepquery-2.0.2.jar -i query/sw480_query.fa -t protein -s 1 -db ref/gencode.v45.pc_translations.fa -b CPTAC_TCGA_Colon_Cancer_Proteome_PDC000111 -fast -cpu 4 -o /media/tansel/SSDExtea/e12/probe > /media/tansel/SSDExtea/e12/probe.log 2>&1
n403=$(grep -c "403 Forbidden" /media/tansel/SSDExtea/e12/probe.log)
nfiles=$(find /media/tansel/SSDExtea/e12/probe -name "*.mgf" -size +0 2>/dev/null | wc -l)
rm -rf /media/tansel/SSDExtea/e12/probe
if [ "$n403" -eq 0 ] && [ "$nfiles" -gt 0 ]; then echo open; else echo "403 ($n403 refusals, $nfiles files)"; fi
