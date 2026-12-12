
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'cleaned_data_recovery'
OUT = ROOT / 'customer_features'
OUT.mkdir(exist_ok=True)

SHARED_ID = '28504821'


# Φορτώνουμε τα καθαρισμένα αρχεία.

pos = pd.read_csv(
    DATA / 'pos_clean.csv',
    dtype={
        'Basket_ID': 'string',
        'Barcode': 'string',
        'LoyaltyCard_ID': 'string'
    }
)

loyalty = pd.read_csv(
    DATA / 'loyalty_clean.csv',
    dtype={'Cardholder': 'string'}
)

products = pd.read_csv(
    DATA / 'products_clean.csv',
    dtype={'Barcode': 'string'}
)

pos['Date_'] = pd.to_datetime(pos['Date_'], errors='coerce')

print('Αρχικές γραμμές POS:', len(pos))
print('Εγγραφές Loyalty:', len(loyalty))
print('Εγγραφές προϊόντων:', len(products))


# Κρατάμε τις αξιοποιήσιμες συναλλαγές.

valid = (
    pos.LoyaltyCard_ID.str.fullmatch(r'[0-9]+').fillna(False)
    & pos.Basket_ID.notna()
    & pos.Basket_ID.ne('')
    & pos.Date_.notna()
    & np.isfinite(pos.Value_)
    & ~pos.basket_mismatch
)

data = pos.loc[valid].copy()

if data.empty:
    raise ValueError('Δεν υπάρχουν αξιοποιήσιμες συναλλαγές.')

print('\nΓραμμές που χρησιμοποιούνται:', len(data))
print('Γραμμές που αποκλείστηκαν:', len(pos) - len(data))


# Προσθέτουμε τις κατηγορίες των προϊόντων.

data = data.merge(
    products[['Barcode', 'Category A', 'Category B']],
    on='Barcode',
    how='left',
    validate='many_to_one'
)

for c in ['Category A', 'Category B']:
    data[c] = (
        data[c].fillna('UNKNOWN')
        .str.strip()
        .str.upper()
        .replace('', 'UNKNOWN')
    )

print('Γραμμές μετά την ένωση:', len(data))

print('Γραμμές χωρίς γνωστή κατηγορία:',
      (
          data['Category A'].eq('UNKNOWN')
          | data['Category B'].eq('UNKNOWN')
      ).sum())


# Υπολογίζουμε τη συνολική αξία κάθε καλαθιού.

baskets = data.groupby(
    ['LoyaltyCard_ID', 'Basket_ID'],
    as_index=False
).agg(
    basket_date=('Date_', 'first'),
    basket_value=('Value_', 'sum')
)

print('\nΣυνολικά καλάθια:', len(baskets))
print('Ενεργοί πελάτες:', baskets.LoyaltyCard_ID.nunique())


# Προσθέτουμε Recency, Frequency και Average Basket Value.

reference_date = (
    data.Date_.max().normalize() + pd.Timedelta(days=1)
)

customers = baskets.groupby('LoyaltyCard_ID').agg(
    last_purchase=('basket_date', 'max'),
    frequency=('Basket_ID', 'size'),
    avg_basket_value=('basket_value', 'mean')
)

customers['recency'] = (
    reference_date - customers.last_purchase.dt.normalize()
).dt.days

customers = customers.drop(columns='last_purchase')


# Προσθέτουμε την ποικιλομορφία των αγορών.

def entropy(values):
    p = values / values.sum()
    return -(p * np.log2(p)).sum()


known = data.loc[
    data['Category A'].ne('UNKNOWN')
    & data['Category B'].ne('UNKNOWN')
    & data.Value_.gt(0)
]

spending = known.groupby(
    ['LoyaltyCard_ID', 'Category A', 'Category B']
).Value_.sum()

customers['category_entropy'] = (
    spending.groupby(level=0).apply(entropy)
)


# Προσθέτουμε τις αγορές Σαββατοκύριακου.

baskets['is_weekend'] = (
    baskets.basket_date.dt.day_of_week.ge(5)
)

customers['weekend_shopping_ratio'] = (
    baskets.groupby('LoyaltyCard_ID').is_weekend.mean()
)

print('\nΚαλάθια Σαββατοκύριακου:',
      baskets.is_weekend.sum())

print('Ποσοστό καλαθιών Σαββατοκύριακου:',
      round(100 * baskets.is_weekend.mean(), 2), '%')


# Κρατάμε τις έγκυρες αγορές προϊόντων.

purchases = data.loc[
    data.Quantity.gt(0)
    & np.isfinite(data.Quantity)
    & data.Value_.ge(0)
    & ~data.sign_mismatch
    & data.Barcode.str.fullmatch(r'[0-9]+').fillna(False)
].copy()

basket_products = purchases.groupby(
    ['LoyaltyCard_ID', 'Basket_ID']
).Barcode.nunique().reset_index(name='different_products')

print('\nΈγκυρες γραμμές αγορών:', len(purchases))

print('Καλάθια με αξιοποιήσιμα προϊόντα:',
      len(basket_products))


# Προσθέτουμε τις μικρές αγορές.

basket_products['quick_shopping'] = (
    basket_products.different_products.le(3)
)

customers['quick_shopping_ratio'] = (
    basket_products.groupby('LoyaltyCard_ID')
    .quick_shopping.mean()
)

print('\nΜικρά καλάθια:',
      basket_products.quick_shopping.sum())


# Ορίζουμε τα μεγάλα καλάθια με βάση το 85ο εκατοστημόριο.

regular_baskets = basket_products.loc[
    basket_products.LoyaltyCard_ID.ne(SHARED_ID)
]

stock_up_threshold = max(
    4,
    int(np.ceil(
        regular_baskets.different_products.quantile(0.85)
    ))
)

basket_products['stock_up'] = (
    basket_products.different_products.ge(stock_up_threshold)
)

customers['stock_up_ratio'] = (
    basket_products.groupby('LoyaltyCard_ID')
    .stock_up.mean()
)

print('\nΕλάχιστα προϊόντα μεγάλου καλαθιού:',
      stock_up_threshold)

print('Μεγάλα καλάθια:',
      basket_products.stock_up.sum())

print('Ποσοστό μεγάλων καλαθιών:',
      round(100 * basket_products.stock_up.mean(), 2), '%')


# Κρατάμε τις θετικές δαπάνες γνωστών κατηγοριών.

positive = data.loc[data.Value_.gt(0)].copy()

known_spending = positive.loc[
    positive['Category A'].ne('UNKNOWN')
]

total_known_spending = known_spending.groupby(
    'LoyaltyCard_ID'
).Value_.sum()

total_spending = positive.groupby(
    'LoyaltyCard_ID'
).Value_.sum()

print('\nΣυνολική θετική δαπάνη:',
      round(total_spending.sum(), 2))

print('Θετική δαπάνη γνωστών κατηγοριών:',
      round(total_known_spending.sum(), 2))

print('Ποσοστό κάλυψης κατηγοριών:',
      round(
          100 * total_known_spending.sum()
          / total_spending.sum(), 2
      ), '%')


# Προσθέτουμε το ποσοστό δαπανών σε τρόφιμα.

food_spending = known_spending.loc[
    known_spending['Category A'].isin([
        'ΤΡΟΦΙΜΑ',
        'ΦΡΕΣΚΑ ΑΛΛΟΙΩΣΙΜΑ'
    ])
].groupby('LoyaltyCard_ID').Value_.sum()

customers['food_spending_ratio'] = (
    food_spending.reindex(
        total_known_spending.index,
        fill_value=0
    ) / total_known_spending
)

print('\nΣυνολική δαπάνη σε τρόφιμα:',
      round(food_spending.sum(), 2))


# Προσθέτουμε το ποσοστό δαπανών σε φρέσκα προϊόντα.

fresh_food_spending = known_spending.loc[
    known_spending['Category A'].eq('ΦΡΕΣΚΑ ΑΛΛΟΙΩΣΙΜΑ')
].groupby('LoyaltyCard_ID').Value_.sum()

customers['fresh_food_spending_ratio'] = (
    fresh_food_spending.reindex(
        total_known_spending.index,
        fill_value=0
    ) / total_known_spending
)

print('Συνολική δαπάνη σε φρέσκα προϊόντα:',
      round(fresh_food_spending.sum(), 2))


# Προσθέτουμε το ποσοστό δαπανών σε είδη νοικοκυριού.

household_spending = known_spending.loc[
    known_spending['Category A'].isin([
        'ΑΠΟΡΡΥΠΑΝΤΙΚΑ/ΚΑΘΑΡΙΣΤΙΚΑ',
        'ΧΑΡΤΙΚΑ'
    ])
].groupby('LoyaltyCard_ID').Value_.sum()

customers['household_spending_ratio'] = (
    household_spending.reindex(
        total_known_spending.index,
        fill_value=0
    ) / total_known_spending
)

print('Συνολική δαπάνη σε είδη νοικοκυριού:',
      round(household_spending.sum(), 2))


# Προσθέτουμε τις δαπάνες στην αρχή του μήνα.

month_start_spending = positive.loc[
    positive.Date_.dt.day.le(7)
].groupby('LoyaltyCard_ID').Value_.sum()

customers['month_start_spending_ratio'] = (
    month_start_spending.reindex(
        total_spending.index,
        fill_value=0
    ) / total_spending
)

print('\nΔαπάνη τις πρώτες 7 ημέρες του μήνα:',
      round(month_start_spending.sum(), 2))


# Ελέγχουμε τη δραστηριότητα του ύποπτου λογαριασμού.

account = baskets.loc[
    baskets.LoyaltyCard_ID.eq(SHARED_ID)
]

if account.empty:
    raise ValueError(f'Δεν βρέθηκε ο κωδικός {SHARED_ID}.')

first = account.basket_date.min().normalize()
last = account.basket_date.max().normalize()

days = (last - first).days + 1
weeks = days / 7

total_baskets = len(account)
active_days = account.basket_date.dt.normalize().nunique()

account_daily = account.groupby(
    account.basket_date.dt.normalize()
).size()

account_transactions = data.loc[
    data.LoyaltyCard_ID.eq(SHARED_ID)
]

print('\nΕΛΕΓΧΟΣ ΥΠΟΠΤΟΥ ΛΟΓΑΡΙΑΣΜΟΥ')

print('Κωδικός πελάτη:', SHARED_ID)
print('Πρώτη αγορά:', first.date())
print('Τελευταία αγορά:', last.date())
print('Ημερολογιακές ημέρες:', days)
print('Εβδομάδες:', round(weeks, 4))
print('Γραμμές συναλλαγών:', len(account_transactions))
print('Διαφορετικά καλάθια:', total_baskets)
print('Διαφορετικές ημέρες αγορών:', active_days)

print('Καλάθια ανά εβδομάδα:',
      round(total_baskets / weeks, 2))

print('Καλάθια ανά ημερολογιακή ημέρα:',
      round(total_baskets / days, 2))

print('Καλάθια ανά ενεργή ημέρα:',
      round(total_baskets / active_days, 2))

print('Ημέρες αγορών ανά εβδομάδα:',
      round(active_days / weeks, 2))

print('Μέγιστα καλάθια σε μία ημέρα:',
      account_daily.max())

print('Συνολική χρηματική αξία:',
      round(account.basket_value.sum(), 2))

print('Ποσοστό επί του συνόλου των καλαθιών:',
      round(100 * total_baskets / len(baskets), 2), '%')

print('Μέγιστα καλάθια άλλου πελάτη:',
      customers.loc[
          customers.index != SHARED_ID,
          'frequency'
      ].max())


# Προσθέτουμε το Status των πελατών.

customers = customers.reset_index()

customers = customers.merge(
    loyalty[['Cardholder', 'Status']],
    left_on='LoyaltyCard_ID',
    right_on='Cardholder',
    how='left',
    validate='one_to_one'
)

customers['Status'] = customers.Status.fillna('Unknown')

customers = customers.drop(columns='Cardholder')


# Επισημαίνουμε τον πιθανό κοινόχρηστο λογαριασμό.

customers['suspected_shared_account'] = (
    customers.LoyaltyCard_ID.eq(SHARED_ID)
)


# Επισημαίνουμε πελάτες με πιθανό περιορισμένο χρόνο.

customers['possible_weekday_time_constraints'] = (
    customers.weekend_shopping_ratio.ge(0.50)
    & customers.frequency.ge(10)
    & ~customers.suspected_shared_account
)

regular_count = (~customers.suspected_shared_account).sum()

time_limited = customers.possible_weekday_time_constraints.sum()

print('\nΠΙΘΑΝΟΣ ΠΕΡΙΟΡΙΣΜΕΝΟΣ ΧΡΟΝΟΣ ΤΙΣ ΚΑΘΗΜΕΡΙΝΕΣ')

print('Πελάτες που πληρούν τις προϋποθέσεις:',
      time_limited)

print('Ποσοστό πελατών:',
      round(100 * time_limited / regular_count, 2), '%')


# Οργανώνουμε τις τελικές στήλες.

features = [
    'recency',
    'frequency',
    'avg_basket_value',
    'category_entropy',
    'weekend_shopping_ratio',
    'quick_shopping_ratio',
    'stock_up_ratio',
    'food_spending_ratio',
    'fresh_food_spending_ratio',
    'household_spending_ratio',
    'month_start_spending_ratio'
]

customers = customers[
    [
        'LoyaltyCard_ID',
        'Status',
        'suspected_shared_account',
        'possible_weekday_time_constraints'
    ] + features
]


# Ελέγχουμε τα χαρακτηριστικά χωρίς τον ύποπτο λογαριασμό.

regular = customers.loc[
    ~customers.suspected_shared_account,
    features
]

print('\nΕΛΛΙΠΕΙΣ ΤΙΜΕΣ')

missing = pd.DataFrame({
    'missing_values': regular.isna().sum(),
    'percentage': (regular.isna().mean() * 100).round(2)
})

print(missing)

print('\nΠΕΡΙΓΡΑΦΙΚΑ ΣΤΑΤΙΣΤΙΚΑ')
print(regular.describe().round(3).T)

print('\nΑΣΥΜΜΕΤΡΙΑ ΚΑΤΑΝΟΜΩΝ')
print(regular.skew().round(3))


# Ελέγχουμε τις συσχετίσεις.

print('\nΣΥΣΧΕΤΙΣΕΙΣ SPEARMAN')

corr = regular.corr(method='spearman')

print(corr.round(2).to_string())

print('\nΙΣΧΥΡΕΣ ΣΥΣΧΕΤΙΣΕΙΣ')

strong_correlations = 0

for i in range(len(features)):
    for k in range(i + 1, len(features)):

        value = corr.iloc[i, k]

        if abs(value) >= 0.85:
            print(
                features[i], '-',
                features[k], ':',
                round(value, 3)
            )

            strong_correlations += 1

print('Συνολικά ζεύγη με ισχυρή συσχέτιση:',
      strong_correlations)


# Ελέγχουμε τις ακραίες τιμές.

print('\nΑΚΡΑΙΕΣ ΤΙΜΕΣ - IQR')

for c in features:

    values = regular[c].dropna()

    if values.empty:
        print(f'{c}: Δεν υπάρχουν διαθέσιμες τιμές')
        continue

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    if iqr == 0:
        print(f'{c}: Μηδενικό IQR')
        continue

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = (
        (values < lower)
        | (values > upper)
    ).sum()

    percentage = 100 * count / len(values)

    print(f'{c}: {count} ({percentage:.2f}%)')


# Αξιολογούμε τις τελικές μεταβλητές.

print('\nΑΞΙΟΛΟΓΗΣΗ ΧΑΡΑΚΤΗΡΙΣΤΙΚΩΝ')

for c in features:

    missing_percentage = regular[c].isna().mean() * 100
    unique_values = regular[c].nunique()

    if unique_values <= 1:
        print(f'{c}: Μηδενική μεταβλητότητα')

    elif missing_percentage > 20:
        print(f'{c}: Πολλές ελλιπείς τιμές ({missing_percentage:.2f}%)')

    elif missing_percentage > 0:
        print(f'{c}: Ελλιπείς τιμές ({missing_percentage:.2f}%)')

    else:
        print(f'{c}: Πλήρες, με μεταβλητότητα')


# Ελέγχουμε την ποιότητα των τελικών δεδομένων.

ratio_features = [
    'weekend_shopping_ratio',
    'quick_shopping_ratio',
    'stock_up_ratio',
    'food_spending_ratio',
    'fresh_food_spending_ratio',
    'household_spending_ratio',
    'month_start_spending_ratio'
]

tests = {

    'Μία γραμμή ανά πελάτη':
        customers.LoyaltyCard_ID.is_unique,

    'Διατήρηση ενεργών πελατών':
        len(customers) == data.LoyaltyCard_ID.nunique(),

    'Διατήρηση γραμμών κατά την ένωση':
        len(data) == int(valid.sum()),

    'Σωστό πλήθος καλαθιών':
        customers.frequency.sum() == len(baskets),

    'Μοναδικά καλάθια':
        baskets.Basket_ID.is_unique,

    'Διατήρηση χρηματικής αξίας':
        np.isclose(
            (customers.frequency * customers.avg_basket_value).sum(),
            data.Value_.sum(),
            rtol=0,
            atol=1e-6
        ),

    'Χωρίς ελλιπείς ή άπειρες τιμές':
        np.isfinite(
            customers[features].to_numpy(dtype=float)
        ).all(),

    'Έγκυρες τιμές Recency και Frequency':
        customers.recency.ge(0).all()
        and customers.frequency.gt(0).all(),

    'Έγκυρη ποικιλία κατηγοριών':
        customers.category_entropy.ge(-1e-10).all(),

    'Έγκυρα ποσοστά':
        all(
            customers[c].between(0, 1).all()
            for c in ratio_features
        ),

    'Συνέπεια μικρών και μεγάλων καλαθιών':
        (
            customers.quick_shopping_ratio
            + customers.stock_up_ratio
        ).le(1 + 1e-10).all(),

    'Συνέπεια δαπανών σε φρέσκα προϊόντα':
        (
            customers.fresh_food_spending_ratio
            <= customers.food_spending_ratio + 1e-10
        ).all(),

    'Συνέπεια δαπανών τροφίμων και νοικοκυριού':
        (
            customers.food_spending_ratio
            + customers.household_spending_ratio
        ).le(1 + 1e-10).all(),

    'Ένας επισημασμένος κοινόχρηστος λογαριασμός':
        customers.suspected_shared_account.sum() == 1,

    'Σωστή επισήμανση περιορισμένου χρόνου':
        customers.possible_weekday_time_constraints.eq(
            customers.weekend_shopping_ratio.ge(0.50)
            & customers.frequency.ge(10)
            & ~customers.suspected_shared_account
        ).all()
}

print('\nQUALITY TESTS')

for name, passed in tests.items():
    print(f'{"PASS" if passed else "FAIL"} | {name}')

print(f'\nQuality tests passed: {sum(tests.values())}/{len(tests)}')

if not all(tests.values()):
    raise ValueError('Τα δεδομένα χρειάζονται επιπλέον έλεγχο.')


# Αποθηκεύουμε το τελικό αρχείο.

customers.to_csv(
    OUT / 'customer_features.csv',
    index=False,
    encoding='utf-8-sig'
)

print('\nΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ')

print('Συνολικοί πελάτες:', len(customers))

print('Ύποπτοι λογαριασμοί:',
      customers.suspected_shared_account.sum())

print('Πελάτες για αρχικό Clustering:', len(regular))

print('Πελάτες με πιθανό περιορισμένο χρόνο:',
      customers.possible_weekday_time_constraints.sum())

print('Συνολικά υποψήφια features:', len(features))

print('Συνολικές στήλες:', len(customers.columns))

print('Ελλιπείς τιμές:',
      customers[features].isna().sum().sum())

print('Αρχείο:', OUT / 'customer_features.csv')
