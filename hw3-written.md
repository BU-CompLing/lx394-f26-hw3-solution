# HW 3 Solution

### Problem 1a

`d1 | d2` is a `dict` containing the key–value pairs of _both_ `d1` and `d2`. If `d1` and `d2` share a key, then the value from `d2` is used.

### Problem 1b 

| col1 | col2 | col3 |
|---|---|---|
| 1 | 2 | 3 |
| 4 | 5 | 6 |
| 7 | 8 | 9 |
| 10 | 11 | 12 |

`next(reader)` returns the next row of the CSV file being read by `reader`, and "skips" it so that for-loops over `reader` begin with the second row (row 1) instead of the first row (row 0).

**Optional:** If you were to experiment further, you might find that calling `next(reader)` twice skips the first _two_ rows of the CSV file. So if you were to run the following code:

```python
with open("data/sample_data.csv", "r") as f:
    reader = csv.reader(f)
    _ = next(reader)
    _ = next(reader)
    for row in reader:
        print(row)
```

you would get:
```
['4', '5', '6']
['7', '8', '9']
['10', '11', '12']
```

### Problem 1g
In code cell 1, we have `x == 1`, `y == 2`, and `z == 3`.

In code cell 2, we have `x == ("a", 1)`, `y == ("b", 2)`, `z == ("c", 3)`.

In code cell 3, we are looping over `l1` and `l2` simultaneously. During the loop, `x` is the current value from `l1`, and `y` is the current value from `l2`.

Alternatively, we can think of the loop as looping over `zip(l1, l2)`, which is a `list`-like object of `tuple`s (ordered pairs) from `l1` and `l2`. During the loop, `x` is the first item in the `tuple`, and `y` is the second item in the `tuple`.

In general, there are two ways to set multiple variables at the same time.
- Put a comma-delimited sequence of variables on the left-hand side of `=` and a comma-delimited sequence of variables on the right-hand side of `=`. There needs to be the same number of variables as values, and the `i`th variable is assigned the `i`th value.
- Put a comma-delimited sequence of variables on the left-hand side of `=` and a `list`, `tuple`, or other ordered collection of values on the right-hand side of `=`. The length of the `list`/`tuple` needs to match the number of variables, and the `i`th variable is assigned the value of item `i - 1` in the `list`/`tuple`.

### Problem 3b

| Model Type | Dataset | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Subject + Message | Dev | **.948** | **.915** | **.992** | **.952** |
| Subject Only | Dev | .853 | .897 | .807 | .850 |
| Message Only | Dev | .918 | .870 | .988 | .926 |
| Subjects + Messages | Test |  .944 | .908 | .991 | .948 |

### Problem 3c

- In general, the _message_ is more useful for spam classification than the subject, because the Message Only model has a higher dev accuracy and F1 than the Subject Only model.
  - _Optional observation: the Subject Only model has a higher precision than the Message Only model, even though the Message Only model is stronger elsewhere._
- Yes: adding subjects to the Message Only model increases accuracy by .03, precision by .045, and F1 by .026 on the dev set. We calculate these numbers by subtracting the Message Only results from the Subject + Message results.
  - _Optional observation: while the Message Only model underperforms the Subject Only model in terms of precision, adding subjects more than makes up for this gap._
- When using the correct version of the Enron Spam Dataset, it is no longer true that the models are driven by spam-related features. Now, the most informative features seem to be abbreviations and other jargon specific to Enron's internal emails: fyi, 713, ect, stinson.
  - _Optional hypothesis: this suggests that our spam classifiers might perform poorly on other datasets, where we cannot assume that ham emails look like Enron emails._
