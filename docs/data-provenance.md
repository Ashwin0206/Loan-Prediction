# Dataset provenance and licensing

## Loan application dataset

**ID:** `synthetic`  
**Source:** generated locally by `backend/app/main.py::demo_data` with NumPy seed 23.  
**License:** no external dataset license; this is a synthetic educational artifact.  
**Schema:** `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `LoanAmountTerm`, `CreditHistory`, `EmploymentStatus`, `MaritalStatus`, `EducationLevel`, `PropertyArea`, `Dependents`, and `Loan_Status` (`Y` / `N`).  
**Limitations:** labels are generated from a hand-authored formula and random noise. The data is not sourced from applicants, a lender, or a public loan dataset. Results are a pipeline exercise only.

## Public credit-approval benchmark

**ID:** `uci-credit-approval`  
**Original source:** J. R. Quinlan, *Credit Approval* (1987), UCI Machine Learning Repository, DOI [10.24432/C5FS30](https://doi.org/10.24432/C5FS30), [dataset record](https://archive.ics.uci.edu/dataset/27/credit+approval).  
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the UCI record. Attribution is included here and in model metadata.  
**Schema:** 690 rows; predictors `A1` through `A15`; target `A16` (`+` / `-`). Numeric predictors are `A2`, `A3`, `A8`, `A11`, `A14`, `A15`; remaining predictors are categorical. The original record states that the attributes and values are anonymized and several fields contain missing values.  
**Limitations:** this is a credit-card application acceptance task, not a loan-approval dataset. The anonymized predictor meanings are unavailable, and sensitive-attribute screening cannot be verified. It is therefore trained and saved as a separate benchmark model. It cannot replace the existing loan-form model or produce predictions for the loan form. Do not interpret its benchmark as evidence about loans or current lending.

The raw UCI archive is `backend/data/credit-approval.zip`; the app converts `crx.data` to the normalized local CSV on startup. The normalized file retains the original `A1`–`A16` names and uses `?` as missing data for training-time imputation. The UCI file is used under CC BY 4.0 with attribution above.

## Other popular loan dataset

The commonly circulated Kaggle *Loan Prediction Problem Dataset* is listed with an **Unknown** license on its Kaggle record: [Kaggle dataset page](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset). It is not copied into this project or auto-downloaded. A user can stage a compatible CSV only when they have the right to use it; the app records such a file as user-provided with unverified provenance.
