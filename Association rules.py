import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Create a dataframe
dataset = [
    ['Bread', 'Butter'],
    ['Bread', 'Butter', 'Milk'],
    ['Milk'],
    ['Bread', 'Butter'],
    ['Bread', 'Milk']
]

# Convert to one-hot encoding
from mlxtend.preprocessing import TransactionEncoder


te = TransactionEncoder()
te_data = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_data, columns=te.columns_)

print(df)

#Step 2
#find frequent item sets(Support)
# Find itemsets with Support >=0.5
#We apply support to the TE data because TE transforms the shopping data into a "True/False table" where Apriori can easily count how often items appear together.

frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)
#use_colnames=True tells apriori to show real item names instead of indexes.
print(frequent_itemsets)

#Step 3
# Generate rules with confidence >= 0.7
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

#Support = How common the itemset is.

#Confidence = How often the rule is correct.

#Lift = How strong the relationship is.
#You can also use other metrics like:

#"lift"

#"support"

#"leverage"

#"conviction"

#but "confidence" is the most common and easiest to understand for beginners.

#Confidence tells us how often items in B are bought when items in A are already bought.





