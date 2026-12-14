"""Non-mutating transformation analysis and explicit schema comparison."""
import pandas as pd
from difflib import SequenceMatcher
from .profiler import numeric_values, infer_column_type
from .standardiser import is_missing
from .cleaner import handle_missing


def impact(before, after, renames=None):
    renames = renames or {}
    rows = []
    for col in before.columns:
        target = renames.get(col, col)
        if target not in after: continue
        a, b = before[col], after[target]
        x, y = numeric_values(a), numeric_values(b)
        row = {'column': col, 'missing_before': int(is_missing(a).sum()), 'missing_after': int(is_missing(b).sum()), 'unique_before': int(a[~is_missing(a)].nunique()), 'unique_after': int(b[~is_missing(b)].nunique())}
        for label, values in [('before', x), ('after', y)]:
            row['numeric_count_'+label] = len(values)
            for metric, value in [('mean', values.mean()), ('median', values.median()), ('std', values.std(ddof=0))]:
                row[metric+'_'+label] = value
        rows.append(row)
    return {'rows_before': len(before), 'rows_after': len(after), 'retention': len(before.index.intersection(after.index))/len(before) if len(before) else None, 'columns': pd.DataFrame(rows)}


def risk(result, before, schema):
    """Conservative heuristic, not a probability or factual accuracy estimate."""
    reasons = []
    if result.removed_ids:
        fraction = len(result.removed_ids)/max(1,len(before))
        reasons.append(f'Removes {fraction:.1%} of current rows.')
        return ('High' if fraction >= .05 else 'Medium', reasons)
    if result.operation == 'Handle missing values' and result.params.get('strategy') != 'flag':
        reasons.append('Imputation introduces estimated or copied values, not verified facts.')
    protected = {c for c,r in schema.get('columns',{}).items() if r.get('unique') or r.get('type') in ('id','email','phone')}
    if not result.changes.empty and protected.intersection(result.changes['column']):
        return 'High', reasons + ['Changes an identifier, unique field or contact field.']
    if result.flagged.shape[0]: reasons.append('Some values require manual review.')
    if not result.changes.empty: reasons.append('Changes existing cell values; inspect the preview.')
    return ('Medium' if reasons else 'Low', reasons or ['No cell values or rows changed; review structural changes.'])


def compare_strategies(df, column):
    rows=[]
    for strategy in ('flag','mean','median','mode','drop_rows'):
        result=handle_missing(df,[column],strategy)
        summary=impact(df[[column]],result.df[[column]])
        row=summary['columns'].iloc[0].to_dict()
        rows.append({'strategy':strategy,'rows_retained':summary['rows_after'],'retention':summary['retention'], 'warnings':'; '.join(result.warnings), **row})
    return pd.DataFrame(rows)


def capture_schema(df):
    return {'columns': {str(c): {'inferred_type':infer_column_type(df[c]), 'missing_rate':float(is_missing(df[c]).mean()) if len(df) else None} for c in df}}


def schema_drift(baseline, df):
    expected=baseline['columns']; observed=capture_schema(df)['columns']; rows=[]
    added=set(observed)-set(expected)
    for c in sorted(set(expected)-set(observed)):
        candidates=[(SequenceMatcher(None,c.casefold(),n.casefold()).ratio(),n) for n in added if expected[c]['inferred_type']==observed[n]['inferred_type']]
        score,name=max(candidates,default=(0,''))
        rows.append({'column':c,'issue':'Missing column','detail':f'Possible mapping: {name} (name similarity {score:.2f}); verify manually' if score>=.5 else 'No compatible suggestion'})
    for c in sorted(added): rows.append({'column':c,'issue':'Additional column','detail':'Review schema'})
    for c in sorted(set(expected)&set(observed)):
        a,b=expected[c],observed[c]
        if a['inferred_type']!=b['inferred_type']: rows.append({'column':c,'issue':'Inferred type changed','detail':f"{a['inferred_type']} → {b['inferred_type']}"})
        if a['missing_rate'] is not None and b['missing_rate'] is not None and abs(a['missing_rate']-b['missing_rate'])>=.05: rows.append({'column':c,'issue':'Missing rate changed','detail':f"{a['missing_rate']:.1%} → {b['missing_rate']:.1%}"})
    return pd.DataFrame(rows,columns=['column','issue','detail'])
