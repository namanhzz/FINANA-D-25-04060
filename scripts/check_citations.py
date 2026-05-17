"""Quick citation/label cross-check for the manuscript revision."""
import re
import sys

tex = open('paper/elsarticle-template-harv.tex', encoding='utf-8').read()
bib = open('paper/mybib.bib', encoding='utf-8').read()

cite_re = re.compile(r'\\cite[a-zA-Z]*\{([^}]+)\}')
cited_flat = set()
for m in cite_re.finditer(tex):
    for k in m.group(1).split(','):
        cited_flat.add(k.strip())

bib_re = re.compile(r'@\w+\{([^,]+),')
defined = set(m.group(1).strip() for m in bib_re.finditer(bib))

print(f'Citations in tex: {len(cited_flat)}')
print(f'Bib entries:      {len(defined)}')
missing = cited_flat - defined
unused = defined - cited_flat
if missing:
    print(f'MISSING in bib: {sorted(missing)}')
    sys.exit(1)
print('All citations resolve.')
if unused:
    print(f'Unused bib entries: {sorted(unused)}')

# Now check labels vs refs
label_re = re.compile(r'\\label\{([^}]+)\}')
ref_re = re.compile(r'\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}')
labels = set(m.group(1).strip() for m in label_re.finditer(tex))
refs = set(m.group(1).strip() for m in ref_re.finditer(tex))
print(f'\nLabels: {len(labels)}')
print(f'Refs:   {len(refs)}')
missing_labels = refs - labels
if missing_labels:
    print(f'MISSING labels (referenced but not defined): {sorted(missing_labels)}')
    sys.exit(2)
print('All \\ref{} targets exist as \\label{}.')
