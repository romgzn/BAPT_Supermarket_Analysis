from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'cleaned_data_recovery'
OUT.mkdir(exist_ok=True)

audit, tests = [], []


def report(step, metric, count):
    audit.append(dict(step=step, metric=metric, count=count))
    print(f'{step} | {metric}: {count}')


def test(name, condition):
    tests.append(dict(test=name, passed=bool(condition)))
    print(f"{'PASS' if condition else 'FAIL'} | {name}")


# 1. Φορτώνουμε τα αρχεία και αφαιρούμε τις εντελώς κενές γραμμές.

def load(name, cols):
    d = pd.read_csv(
        ROOT / name,
        dtype='string',
        keep_default_na=False,
        encoding='utf-8-sig',
        skip_blank_lines=False
    )

    d.columns = d.columns.str.strip()

    if set(d.columns) != set(cols):
        raise ValueError(f'Unexpected schema: {name}')

    report(name, 'Initial rows', len(d))

    clean = d.apply(lambda c: c.str.strip())

    report(
        name, 'Trimmed rows',
        int(clean.ne(d).any(axis=1).sum())
    )

    empty = clean.eq('').all(axis=1)

    report(name, 'Empty rows skipped', int(empty.sum()))

    clean = clean.loc[~empty].copy()
    clean.insert(0, 'source_row', clean.index + 2)

    for c in cols:
        report(name, f'Missing {c}', int(clean[c].eq('').sum()))

    return clean.reset_index(drop=True)


cols = [
    'Basket_ID', 'Date_', 'Barcode',
    'Quantity', 'Value_', 'LoyaltyCard_ID'
]

pos_file = (
    'POS_Data (2).csv'
    if (ROOT / 'POS_Data (2).csv').exists()
    else 'POS_Data.csv'
)

loyalty_file = 'Loyalty.csv'
products_file = 'Hierarchy_Categories_Barcodes.csv'

p = load(pos_file, cols)

l = load(
    loyalty_file,
    ['Cardholder', 'Status']
)

h = load(
    products_file,
    ['Barcode', 'Category A', 'Category B', 'Category C']
)

raw = p.copy()


# 2. Ελέγχουμε και διορθώνουμε τα αναγνωριστικά και τις ημερομηνίες.

def normalize_id(s):
    return s.str.replace(r'^([0-9]+)\.0+$', r'\1', regex=True)


def digits(s):
    return s.str.fullmatch(r'[0-9]+').fillna(False)


for c in ['Barcode', 'LoyaltyCard_ID']:
    old = p[c].copy()
    p[c] = normalize_id(p[c])

    report('Repair', c + ' format', int(old.ne(p[c]).sum()))


parts = p.Basket_ID.str.extract(
    r'^C([0-9]+)B[0-9]+D([0-9]{8})$'
)

date = pd.to_datetime(
    p.Date_, format='%Y-%m-%d', errors='coerce'
).fillna(
    pd.to_datetime(
        p.Date_, format='%d/%m/%Y', errors='coerce'
    )
)

basket_date = pd.to_datetime(
    parts[1], format='%Y%m%d', errors='coerce'
)

p['date_recovered'] = date.isna() & basket_date.notna()
p['Date_'] = date.fillna(basket_date)

p['card_recovered'] = (
    ~digits(p.LoyaltyCard_ID) & parts[0].notna()
)

p.loc[p.card_recovered, 'LoyaltyCard_ID'] = parts.loc[
    p.card_recovered, 0
]

report('Repair', 'Dates recovered', int(p.date_recovered.sum()))

report(
    'Repair', 'Customer IDs recovered',
    int(p.card_recovered.sum())
)


# 3. Συμπληρώνουμε ελλιπείς τιμές με βάση την τιμή του ίδιου προϊόντος.

for c in ['Quantity', 'Value_']:
    p[c] = (
        pd.to_numeric(p[c], errors='coerce')
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )

    p[c + '_original'] = p[c]

    report('Numeric values', f'Missing or invalid {c}',
           int(p[c].isna().sum()))


valid = (
    p.Quantity.gt(0)
    & p.Value_.gt(0)
    & digits(p.Barcode)
)

ref = p.loc[valid, ['Barcode', 'Quantity', 'Value_']].copy()

ref['price'] = ref.Value_ / ref.Quantity

stats = ref.groupby('Barcode').price.agg(
    n='size',
    median='median',
    low=lambda s: s.quantile(.1),
    high=lambda s: s.quantile(.9)
)

stable = (
    stats.n.ge(10)
    & ((stats.high - stats.low) / stats['median']).le(.05)
)

price = p.Barcode.map(
    stats.loc[stable, 'median']
).astype(float)

p['value_estimated'] = (
    p.Value_.isna()
    & p.Quantity.gt(0)
    & price.notna()
)

p.loc[p.value_estimated, 'Value_'] = (
    p.Quantity * price
).round(2)

p['quantity_estimated'] = (
    p.Quantity.isna()
    & p.Value_.gt(0)
    & price.notna()
)

p.loc[p.quantity_estimated, 'Quantity'] = (
    p.Value_ / price
).round(3)

report('Repair', 'Values estimated', int(p.value_estimated.sum()))

report(
    'Repair', 'Quantities estimated',
    int(p.quantity_estimated.sum())
)

report(
    'Numeric values', 'Remaining missing Quantity',
    int(p.Quantity.isna().sum())
)

report(
    'Numeric values', 'Remaining missing Value_',
    int(p.Value_.isna().sum())
)

report(
    'Financial reconciliation', 'Original observed value',
    round(p.Value__original.sum(), 2)
)

report(
    'Financial reconciliation', 'Final value including estimates',
    round(p.Value_.sum(), 2)
)

report(
    'Financial reconciliation', 'Estimated value added',
    round(p.loc[p.value_estimated, 'Value_'].sum(), 2)
)


# 4. Εντοπίζουμε και επισημαίνουμε τις προβληματικές συναλλαγές.

p['possible_duplicate'] = p.duplicated(cols, keep=False)

p['zero_value'] = p.Value_.eq(0)
p['zero_quantity'] = p.Quantity.eq(0)

p['sign_mismatch'] = (
    (p.Quantity.lt(0) & p.Value_.gt(0))
    | (p.Quantity.gt(0) & p.Value_.lt(0))
)

p['basket_mismatch'] = (
    ~parts[0].eq(p.LoyaltyCard_ID)
    | ~parts[1].eq(p.Date_.dt.strftime('%Y%m%d'))
).fillna(True)

for c in [
    'possible_duplicate',
    'zero_value',
    'zero_quantity',
    'sign_mismatch',
    'basket_mismatch'
]:
    report('Business rules', c, int(p[c].sum()))


# 5. Καθαρίζουμε τα στοιχεία των πελατών και των προϊόντων.

status = {
    'family': 'Family',
    'elder': 'Elder',
    'woman': 'Woman',
    'man': 'Man',
    'couple': 'Couple',
    'na': 'Unknown',
    '': 'Unknown'
}

old = l.Status.copy()

l.Status = old.str.casefold().map(status).fillna('Unknown')

report(
    'Loyalty', 'Status standardized',
    int(old.ne(l.Status).sum())
)

report(
    'Loyalty', 'Unknown status',
    int(l.Status.eq('Unknown').sum())
)


def reference(d, key, name, fields):
    old_key = d[key].copy()
    d[key] = normalize_id(d[key])

    report(name, 'Key formats corrected',
           int(old_key.ne(d[key]).sum()))

    bad = ~digits(d[key])

    d.loc[bad].to_csv(
        OUT / f'{name}_unusable_keys.csv',
        index=False
    )

    report(
        name, 'Unusable key rows saved separately',
        int(bad.sum())
    )

    d = d.loc[~bad].copy()

    conflicts = []
    rows = []

    for k, g in d.groupby(key, sort=False):
        row = {key: k}

        for c in fields:
            vals = g[c][~g[c].isin(['', 'Unknown'])].unique()

            row[c] = vals[0] if len(vals) == 1 else 'Unknown'

            if len(vals) > 1:
                conflicts.append((k, c))

        rows.append(row)

    report(name, 'Rows consolidated', len(d) - len(rows))

    report(
        name, 'Conflicting fields marked Unknown',
        len(conflicts)
    )

    pd.DataFrame(
        conflicts, columns=[key, 'field']
    ).to_csv(
        OUT / f'{name}_conflicts.csv',
        index=False
    )

    return pd.DataFrame(rows, columns=[key] + fields)


l = reference(
    l, 'Cardholder', 'loyalty', ['Status']
)

h = reference(
    h, 'Barcode', 'products',
    ['Category A', 'Category B', 'Category C']
)


# 6. Συμπληρώνουμε τους κωδικούς που λείπουν και ενώνουμε τα αρχεία.

l['reference_source'] = 'Loyalty'
h['reference_source'] = 'Hierarchy'

missing_l = p.loc[
    digits(p.LoyaltyCard_ID)
    & ~p.LoyaltyCard_ID.isin(l.Cardholder),
    'LoyaltyCard_ID'
]

missing_h = p.loc[
    digits(p.Barcode)
    & ~p.Barcode.isin(h.Barcode),
    'Barcode'
]

report(
    'Coverage', 'Transaction rows without customer reference',
    len(missing_l)
)

report(
    'Coverage', 'Transaction rows without product reference',
    len(missing_h)
)

report(
    'Recovery', 'Observed customer IDs added',
    missing_l.nunique()
)

report(
    'Recovery', 'Observed product IDs added',
    missing_h.nunique()
)

l = pd.concat(
    [
        l,
        pd.DataFrame({
            'Cardholder': missing_l.unique(),
            'Status': 'Unknown',
            'reference_source': 'POS only'
        })
    ],
    ignore_index=True
)

h = pd.concat(
    [
        h,
        pd.DataFrame({
            'Barcode': missing_h.unique(),
            'Category A': 'Unknown',
            'Category B': 'Unknown',
            'Category C': 'Unknown',
            'reference_source': 'POS only'
        })
    ],
    ignore_index=True
)

j = p.merge(
    l.rename(columns={'reference_source': 'customer_source'}),
    left_on='LoyaltyCard_ID',
    right_on='Cardholder',
    how='left',
    validate='many_to_one'
)

j = j.merge(
    h.rename(columns={'reference_source': 'product_source'}),
    on='Barcode',
    how='left',
    validate='many_to_one'
)

for c in [
    'Status',
    'Category A',
    'Category B',
    'Category C',
    'customer_source',
    'product_source'
]:
    j[c] = j[c].fillna('Unknown')

j['ready_for_sales'] = (
    j.Value_.notna()
    & j.Date_.notna()
    & j.Basket_ID.ne('')
)

j['ready_for_customer_analysis'] = (
    j.ready_for_sales
    & digits(j.LoyaltyCard_ID)
    & ~j.basket_mismatch
)

j['ready_for_quantity_analysis'] = (
    j.Quantity.gt(0)
    & ~j.sign_mismatch
)

j['needs_review'] = (
    j.possible_duplicate
    | j.zero_quantity
    | j.sign_mismatch
    | j.basket_mismatch
    | j.zero_value
    | j.value_estimated
    | j.quantity_estimated
    | ~j.ready_for_customer_analysis
    | ~j.ready_for_quantity_analysis
    | j.customer_source.ne('Loyalty')
    | j.product_source.ne('Hierarchy')
)

for c in [
    'ready_for_sales',
    'ready_for_customer_analysis',
    'ready_for_quantity_analysis',
    'needs_review'
]:
    report('Result', c, int(j[c].sum()))


# 7. Ελέγχουμε την ποιότητα και την ακεραιότητα των δεδομένων.

test(
    'Every non-empty transaction retained',
    len(j) == len(raw)
)

test(
    'Unique source rows',
    j.source_row.is_unique
)

test(
    'Unique customer keys',
    l.Cardholder.is_unique
)

test(
    'Unique product keys',
    h.Barcode.is_unique
)

test(
    'Valid customer IDs represented',
    j.loc[
        digits(j.LoyaltyCard_ID), 'Cardholder'
    ].notna().all()
)

test(
    'Valid product IDs represented',
    j.loc[
        digits(j.Barcode), 'product_source'
    ].ne('Unknown').all()
)

test(
    'Observed values unchanged',
    j.loc[j.Value__original.notna(), 'Value_'].eq(
        j.loc[j.Value__original.notna(), 'Value__original']
    ).all()
)

test(
    'Observed quantities unchanged',
    j.loc[j.Quantity_original.notna(), 'Quantity'].eq(
        j.loc[j.Quantity_original.notna(), 'Quantity_original']
    ).all()
)

test(
    'Value preserved by joins',
    np.isclose(
        j.Value_.sum(),
        p.Value_.sum(),
        rtol=0,
        atol=1e-6
    )
)

test(
    'Quantity preserved by joins',
    np.isclose(
        j.Quantity.sum(),
        p.Quantity.sum(),
        rtol=0,
        atol=1e-6
    )
)

test(
    'All sales-ineligible rows flagged',
    j.loc[~j.ready_for_sales, 'needs_review'].all()
)


# 8. Αποθηκεύουμε τα καθαρισμένα δεδομένα σε νέα αρχεία.

for name, d in [
    ('pos_original_nonempty', raw),
    ('pos_clean', p),
    ('loyalty_clean', l),
    ('products_clean', h),
    ('transactions_enriched', j),
    ('transactions_review', j.loc[j.needs_review])
]:
    d.to_csv(
        OUT / f'{name}.csv',
        index=False,
        encoding='utf-8-sig',
        date_format='%Y-%m-%d'
    )

    report('Export', name, len(d))

pd.DataFrame(audit).to_csv(
    OUT / 'cleaning_report.csv',
    index=False
)

pd.DataFrame(tests).to_csv(
    OUT / 'quality_tests.csv',
    index=False
)


# 9. Δημιουργούμε μια συνοπτική αναφορά του καθαρισμού.

def metric(step, name):
    return next(
        x['count'] for x in audit
        if x['step'] == step and x['metric'] == name
    )


files = [pos_file, loyalty_file, products_file]

initial = sum(metric(f, 'Initial rows') for f in files)
empty = sum(metric(f, 'Empty rows skipped') for f in files)
trimmed = sum(metric(f, 'Trimmed rows') for f in files)

passed = sum(t['passed'] for t in tests)

summary = f"""
ΑΝΑΦΟΡΑ ΚΑΘΑΡΙΣΜΟΥ ΔΕΔΟΜΕΝΩΝ
==================================================

1. POS DATA
--------------------------------------------------
Αρχικές γραμμές: {metric(pos_file, 'Initial rows')}
Κενές γραμμές που αφαιρέθηκαν: {metric(pos_file, 'Empty rows skipped')}
Γραμμές με περιττά κενά: {metric(pos_file, 'Trimmed rows')}

Προβλήματα που εντοπίστηκαν:
Πιθανές διπλοεγγραφές: {p.possible_duplicate.sum()}
Μηδενικές αξίες: {p.zero_value.sum()}
Μηδενικές ποσότητες: {p.zero_quantity.sum()}
Ασυμφωνίες προσήμου: {p.sign_mismatch.sum()}
Ασυνέπειες καλαθιών: {p.basket_mismatch.sum()}
Ελλιπείς ή μη έγκυρες αξίες: {metric('Numeric values', 'Missing or invalid Value_')}
Ελλιπείς ή μη έγκυρες ποσότητες: {metric('Numeric values', 'Missing or invalid Quantity')}

Διορθώσεις:
Διορθώσεις Barcode: {metric('Repair', 'Barcode format')}
Διορθώσεις κωδικών πελατών: {metric('Repair', 'LoyaltyCard_ID format')}
Ημερομηνίες που ανακτήθηκαν: {p.date_recovered.sum()}
Κωδικοί πελατών που ανακτήθηκαν: {p.card_recovered.sum()}
Αξίες που εκτιμήθηκαν: {p.value_estimated.sum()}
Ποσότητες που εκτιμήθηκαν: {p.quantity_estimated.sum()}
Ελλιπείς αξίες που παραμένουν: {p.Value_.isna().sum()}
Ελλιπείς ποσότητες που παραμένουν: {p.Quantity.isna().sum()}

Τελικές γραμμές: {len(p)}
Πραγματικές συναλλαγές που διαγράφηκαν: {len(raw) - len(p)}

Οι αμφίβολες συναλλαγές διατηρήθηκαν και επισημάνθηκαν.


2. LOYALTY DATA
--------------------------------------------------
Αρχικές γραμμές: {metric(loyalty_file, 'Initial rows')}
Κενές γραμμές που αφαιρέθηκαν: {metric(loyalty_file, 'Empty rows skipped')}

Προβλήματα που εντοπίστηκαν:
Άγνωστα Status αρχικών εγγραφών: {metric('Loyalty', 'Unknown status')}
Μη έγκυροι κωδικοί: {metric('loyalty', 'Unusable key rows saved separately')}
Συναλλαγές χωρίς αρχική εγγραφή πελάτη: {len(missing_l)}

Διορθώσεις:
Τυποποίηση Status: {metric('Loyalty', 'Status standardized')}
Διόρθωση μορφής κωδικών: {metric('loyalty', 'Key formats corrected')}
Ενοποίηση εγγραφών: {metric('loyalty', 'Rows consolidated')}
Αντικρουόμενα πεδία: {metric('loyalty', 'Conflicting fields marked Unknown')}
Κωδικοί πελατών που προστέθηκαν από το POS: {missing_l.nunique()}

Τελικές εγγραφές πελατών: {len(l)}
Τελικές εγγραφές με άγνωστο Status: {l.Status.eq('Unknown').sum()}


3. PRODUCT HIERARCHY
--------------------------------------------------
Αρχικές γραμμές: {metric(products_file, 'Initial rows')}
Κενές γραμμές που αφαιρέθηκαν: {metric(products_file, 'Empty rows skipped')}

Προβλήματα που εντοπίστηκαν:
Μη έγκυροι κωδικοί: {metric('products', 'Unusable key rows saved separately')}
Ελλιπείς Category A: {metric(products_file, 'Missing Category A')}
Ελλιπείς Category B: {metric(products_file, 'Missing Category B')}
Ελλιπείς Category C: {metric(products_file, 'Missing Category C')}
Συναλλαγές χωρίς αρχική εγγραφή προϊόντος: {len(missing_h)}

Διορθώσεις:
Διόρθωση μορφής κωδικών: {metric('products', 'Key formats corrected')}
Ενοποίηση εγγραφών: {metric('products', 'Rows consolidated')}
Αντικρουόμενα πεδία: {metric('products', 'Conflicting fields marked Unknown')}
Κωδικοί προϊόντων που προστέθηκαν από το POS: {missing_h.nunique()}

Τελικές εγγραφές προϊόντων: {len(h)}


4. ΣΥΝΟΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ
==================================================
Αρχικές γραμμές: {initial}
Κενές γραμμές που αφαιρέθηκαν: {empty}
Μη κενές αρχικές γραμμές: {initial - empty}
Γραμμές με περιττά κενά: {trimmed}

Τελικές συναλλαγές: {len(j)}
Τελικές εγγραφές πελατών: {len(l)}
Τελικές εγγραφές προϊόντων: {len(h)}
Σύνολο εγγραφών στους τρεις καθαρισμένους πίνακες: {len(p) + len(l) + len(h)}

Πραγματικές συναλλαγές που διαγράφηκαν: {len(raw) - len(p)}
Νέοι κωδικοί πελατών και προϊόντων: {missing_l.nunique() + missing_h.nunique()}

Αρχική χρηματική αξία: {p.Value__original.sum():.2f}
Τελική χρηματική αξία: {p.Value_.sum():.2f}
Διαφορά χρηματικής αξίας: {p.Value_.sum() - p.Value__original.sum():.2f}

Καταλληλότητα για ανάλυση:
Πωλήσεις: {j.ready_for_sales.sum()}
Πελάτες: {j.ready_for_customer_analysis.sum()}
Ποσότητες: {j.ready_for_quantity_analysis.sum()}

Γραμμές προς διερεύνηση: {j.needs_review.sum()}
Ποσοστό προς διερεύνηση: {100 * j.needs_review.sum() / max(len(j), 1):.2f}%

Έλεγχοι ποιότητας: {passed}/{len(tests)}
Δομική ακεραιότητα: {'PASS' if passed == len(tests) else 'FAIL'}

Τα αρχικά αρχεία παραμένουν αμετάβλητα.
Οι άγνωστες πληροφορίες χαρακτηρίζονται ως Unknown.
Οι αμφίβολες εγγραφές διατηρούνται για περαιτέρω έλεγχο.
Οι δομικοί έλεγχοι δεν επιβεβαιώνουν την ορθότητα κάθε συναλλαγής.
"""

(OUT / 'cleaning_summary.txt').write_text(
    summary.strip(),
    encoding='utf-8'
)

print(f'\nQuality tests passed: {passed}/{len(tests)}')
print('Cleaning summary saved to:', OUT / 'cleaning_summary.txt')

if not all(t['passed'] for t in tests):
    raise SystemExit(1)