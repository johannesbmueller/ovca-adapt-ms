"""Builders for Table 1 and Supplementary Table S1.

Both tables are the same object at different widths: rows are variables, columns are
(cohort, diagnostic category). `compute_table1_cohort` builds one cohort's block and
`build_combined_table1` stitches the six blocks into the wide table.

Supplementary Table S1 is Table 1 with `histology=True`, which appends the sample
subcategory, the histological diagnosis and the FIGO stage. Nothing else differs, so the
two tables cannot drift in formatting or in how a cohort is counted.

Two traps these builders exist to avoid, both of which corrupted Table 1 before:
  * the row key must be scoped to its variable -- "Declined" is a level of Race, Smoking
    AND Alcohol, so keying on the visible label collapses distinct rows into one;
  * ValRP spells its malignant category differently, so categories are normalised before
    they are matched against CATEGORY_ORDER.
"""
import numpy as np
import pandas as pd
from scipy import stats

from utils.paper_utils import (normalise_categories, CATEGORY_ORDER, CATEGORY_SHORT)


def _fmt_pval(p):
    """Format p-value for publication."""
    if p < 0.001:
        return '<0.001'
    elif p < 0.01:
        return f'{p:.3f}'
    elif p < 0.05:
        return f'{p:.3f}'
    else:
        return f'{p:.2f}'


def compute_table1_cohort(meta_df, cohort_name,
                          group_col='Sample category',
                          groups=None, histology=False):
    """Compute an extended demographics table for one cohort.

    Returns a DataFrame with columns:
      Variable | Healthy | Benign | Malignant | MetToOv | Total | p-value

    `histology=True` appends the pathology blocks used by Supplementary Table S1: the
    sample subcategory, the histological diagnosis and the FIGO stage. Table 1 itself is
    built with histology=False, so it is unaffected.
    """
    if groups is None:
        meta_df = normalise_categories(meta_df, group_col)
        groups = [g for g in CATEGORY_ORDER if g in meta_df[group_col].values]
    
    meta = meta_df[meta_df[group_col].isin(groups)].copy()
    short = {g: CATEGORY_SHORT.get(g, g) for g in groups}
    
    rows = []
    
    # --- N ---
    row = {'Variable': 'N', '_key': 'N', 'p-value': ''}
    for g in groups:
        row[short[g]] = str(len(meta[meta[group_col] == g]))
    row['Total'] = str(len(meta))
    rows.append(row)
    
    # --- Helper: continuous variable ---
    def _add_continuous(col_name, label):
        if col_name not in meta.columns:
            return
        meta[col_name] = pd.to_numeric(meta[col_name], errors='coerce')
        row = {'Variable': label, '_key': f'cont::{col_name}'}
        group_vals = []
        for g in groups:
            vals = meta.loc[meta[group_col] == g, col_name].dropna()
            group_vals.append(vals)
            if len(vals) > 0:
                med = vals.median()
                q25, q75 = vals.quantile(0.25), vals.quantile(0.75)
                row[short[g]] = f'{med:.1f} [{q25:.1f}\u2013{q75:.1f}]'
            else:
                row[short[g]] = '\u2014'
        # Total
        all_vals = meta[col_name].dropna()
        if len(all_vals) > 0:
            row['Total'] = (f'{all_vals.median():.1f} '
                            f'[{all_vals.quantile(0.25):.1f}\u2013'
                            f'{all_vals.quantile(0.75):.1f}]')
        else:
            row['Total'] = '\u2014'
        # Kruskal-Wallis p-value
        non_empty = [v.values for v in group_vals if len(v) >= 2]
        if len(non_empty) >= 2:
            stat, pval = stats.kruskal(*non_empty)
            row['p-value'] = _fmt_pval(pval)
        else:
            row['p-value'] = '\u2014'
        rows.append(row)
    
    _add_continuous('Patient age', 'Age (years), median [IQR]')
    _add_continuous('Body mass index', 'BMI (kg/m\u00b2), median [IQR]')
    _add_continuous(
        'CA-125 at the time of blood collection (within 1 week)',
        'CA-125 (U/mL), median [IQR]'
    )
    
    # --- Helper: categorical variable ---
    def _add_categorical(col_name, header):
        if col_name not in meta.columns:
            return
        # Header row with chi-square p-value
        categories_cat = sorted(meta[col_name].dropna().unique())
        
        # Contingency table for chi-square
        ct_data = []
        for g in groups:
            subset = meta[meta[group_col] == g]
            ct_data.append(subset[col_name].value_counts())
        ct = pd.DataFrame(ct_data).fillna(0).T
        
        # Only test if more than one category present
        if ct.shape[0] > 1 and ct.shape[1] > 1 and ct.values.sum() > 0:
            try:
                chi2, pval, _, _ = stats.chi2_contingency(ct.values)
                pval_str = _fmt_pval(pval)
            except ValueError:
                pval_str = '\u2014'
        else:
            pval_str = '\u2014'
        
        rows.append({
            'Variable': header,
            '_key': f'head::{col_name}',
            **{short[g]: '' for g in groups},
            'Total': '',
            'p-value': pval_str,
        })
        
        # Rows per level
        for cat in categories_cat:
            # key scoped to the parent variable: 'Declined' is a level of both
            # Race and Smoking, and a shared key collapses the two rows into one
            row = {'Variable': f'  {cat}', '_key': f'lvl::{col_name}::{cat}', 'p-value': ''}
            for g in groups:
                subset = meta[meta[group_col] == g]
                n = (subset[col_name] == cat).sum()
                pct = n / len(subset) * 100 if len(subset) > 0 else 0
                row[short[g]] = f'{n} ({pct:.1f}%)'
            total_n = (meta[col_name] == cat).sum()
            row['Total'] = f'{total_n} ({total_n / len(meta) * 100:.1f}%)'
            rows.append(row)
    
    _add_categorical('Menopausal status', 'Menopausal status, n (%)')
    _add_categorical('Race', 'Race, n (%)')
    _add_categorical('Smoking', 'Smoking, n (%)')
    _add_categorical('Alcohol consumption (>1 unit per week)',
                     'Alcohol (>1 unit/week), n (%)')
    # Mutation carrier rows removed 2026-12-30 (not recorded systematically; co-author request)

    # Supplementary Table S1 only: the pathology detail. Not recorded for Roswell Park,
    # and stage is recorded only for ovarian malignancy, so these blocks are sparse by
    # construction rather than by error.
    if histology:
        _add_categorical('Sample subcategory', 'Sample subcategory, n (%)')
        _add_categorical('Pathology', 'Histological diagnosis, n (%)')
        _add_categorical('Ovarian Cancer Stage', 'FIGO stage, n (%)')
    
    df_out = pd.DataFrame(rows)
    # Ensure column order
    col_order = ['Variable', '_key'] + [short[g] for g in groups] + ['Total', 'p-value']
    df_out = df_out.reindex(columns=col_order, fill_value='')
    return df_out


def build_combined_table1(table1_parts, cohort_order=None):
    """Combine per-cohort Table 1 parts into a single wide table.
    
    Uses a MultiIndex column header: (Cohort, Category).
    Aligns rows by the Variable column, filling missing variables with blanks.
    """
    if cohort_order is None:
        cohort_order = ['Discovery', 'Val1', 'Val2', 'Val3', 'Val4', 'ValRP']
    
    # Collect all rows across cohorts, keyed by the UNIQUE _key and carrying the display
    # label alongside. Keying on the display label is what corrupted this table: 'Declined'
    # is a level of both Race and Smoking (and 'Other' of both Race and Mutation carrier), so
    # set_index('Variable') built a non-unique index, .loc returned a Series into the cell,
    # and the de-duplication silently merged the two rows into one.
    all_keys, label_of = [], {}
    for c in cohort_order:
        part = table1_parts[c]
        for k, v in zip(part['_key'].values, part['Variable'].values):
            if k not in label_of:
                all_keys.append(k)
                label_of[k] = v

    # Group the keys by the variable they belong to. Collecting in first-appearance order
    # alone puts any level that is absent from Discovery after EVERY other row, so a
    # subcategory seen only in Val1 lands under the last block's heading instead of its
    # own. That is invisible while most levels occur in Discovery and glaring once
    # cohort-specific blocks (histology, stage) are added.
    def _block(key):
        if key.startswith('head::'):
            return key[len('head::'):]
        if key.startswith('lvl::'):
            return key[len('lvl::'):].split('::', 1)[0]
        return None                      # 'N' and 'cont::...' are their own single rows

    block_order, by_block = [], {}
    for k in all_keys:
        b = _block(k)
        tag = b if b is not None else k
        if tag not in by_block:
            block_order.append(tag)
            by_block[tag] = []
        by_block[tag].append(k)
    # heading first, then its levels, in the order the cohorts introduced them
    all_keys = [k for tag in block_order
                for k in sorted(by_block[tag], key=lambda x: not x.startswith('head::'))]

    combined_data = {'Variable': [label_of[k] for k in all_keys]}
    for cohort in cohort_order:
        t = table1_parts[cohort].set_index('_key')
        assert t.index.is_unique, f'{cohort}: _key is not unique'
        for col in t.columns:
            if col == 'Variable':
                continue
            key = f'{cohort}|{col}'
            combined_data[key] = [
                t.loc[k, col] if k in t.index else '' for k in all_keys
            ]
    
    combined = pd.DataFrame(combined_data)
    
    # Create MultiIndex columns
    new_cols = [('', 'Variable')]
    for cohort in cohort_order:
        t = table1_parts[cohort].set_index('_key')
        for col in t.columns:
            if col == 'Variable':
                continue
            new_cols.append((cohort, col))
    
    combined.columns = pd.MultiIndex.from_tuples(new_cols)
    return combined


def style_table1(df):
    """Apply Lancet-style formatting to the combined Table 1."""
    styler = df.style.set_properties(
        **{
            'font-family': 'Arial, Helvetica, sans-serif',
            'font-size': '11px',
            'text-align': 'center',
            'border-bottom': '1px solid #ddd',
            'padding': '4px 8px',
        }
    )
    
    # Left-align the Variable column
    styler = styler.set_properties(
        subset=[('', 'Variable')],
        **{'text-align': 'left', 'font-weight': 'normal'}
    )
    
    # Table-level styles: Lancet uses top/bottom rule (no vertical lines)
    styler = styler.set_table_styles([
        # Top rule
        {'selector': 'thead tr:first-child th',
         'props': [('border-top', '2px solid black'),
                   ('border-bottom', '1px solid black'),
                   ('font-weight', 'bold'),
                   ('font-size', '11px'),
                   ('text-align', 'center'),
                   ('padding', '6px 8px')]},
        {'selector': 'thead tr:last-child th',
         'props': [('border-bottom', '1px solid black'),
                   ('font-size', '10px'),
                   ('text-align', 'center'),
                   ('padding', '4px 8px')]},
        # Bottom rule
        {'selector': 'tbody tr:last-child td',
         'props': [('border-bottom', '2px solid black')]},
        # No vertical borders
        {'selector': 'td, th',
         'props': [('border-left', 'none'),
                   ('border-right', 'none')]},
        # Row hover
        {'selector': 'tbody tr:hover',
         'props': [('background-color', '#f5f5f5')]},
    ])
    
    styler = styler.hide(axis='index')
    return styler


# ---------------------------------------------------------------------------
# Excel output, one style for every manuscript table
# ---------------------------------------------------------------------------
_NUM_RE = None


def _as_number(v):
    """Numeric-looking strings become (value, number_format); anything else (None, fmt).

    The tables are formatted as text upstream ('0.856', '66%'), which Excel flags as
    numbers stored as text. Converting keeps the displayed precision via number_format.
    """
    import re
    global _NUM_RE
    if _NUM_RE is None:
        _NUM_RE = re.compile(r'^(-?\d+)(?:\.(\d+))?(%)?$')
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v), '0'
    if isinstance(v, (float, np.floating)):
        return (None, None) if not np.isfinite(v) else (float(v), 'General')
    m = _NUM_RE.match(v.replace(',', '')) if isinstance(v, str) else None
    if not m:
        return None, None
    dec = m.group(2) or ''
    num = float(f'{m.group(1)}.{dec}' if dec else m.group(1))
    if m.group(3):
        return num / 100, '0' + ('.' + '0' * len(dec) if dec else '') + '%'
    if ',' in str(v):
        return num, '#,##0' + ('.' + '0' * len(dec) if dec else '')
    return num, '0' + ('.' + '0' * len(dec) if dec else '')


def write_table_xlsx(T, path, caption, sheet_name, footnote=None, label_width=46,
                     col_width=15, caption_height=None, bold_sections=False):
    """Write a manuscript table to .xlsx: caption, ruled header, body, optional footnote.

    `T` may have flat columns or two-level (group, sub) columns; a two-level header is
    written as two rows with each group merged across its sub-columns. The first column is
    the row label: labels starting with whitespace are indented, and with `bold_sections`
    the others are bold (section headings). Arial 9 throughout, header frozen.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]
    thin = Side(style='thin', color='000000')
    ncol = T.shape[1]
    two = isinstance(T.columns, pd.MultiIndex)

    ws.cell(row=1, column=1, value=caption)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    c = ws.cell(row=1, column=1)
    c.font = Font(name='Arial', size=9)
    c.alignment = Alignment(wrap_text=True, vertical='top', horizontal='left')
    width_chars = label_width + col_width * (ncol - 1)
    ws.row_dimensions[1].height = caption_height or max(
        30, 12.5 * (len(caption) // max(1, int(width_chars * 1.1)) + 1))

    if two:
        top = ['' if str(a).startswith('Unnamed') else str(a) for a, _ in T.columns]
        sub = [str(b) for _, b in T.columns]
        hdr_rows = [(3, top), (4, sub)]
    else:
        hdr_rows = [(3, [str(x) for x in T.columns])]
    body0 = hdr_rows[-1][0] + 1

    for r, vals in hdr_rows:
        for j, v in enumerate(vals, start=1):
            h = ws.cell(row=r, column=j, value=v)
            h.font = Font(name='Arial', size=9, bold=True)
            h.alignment = Alignment(horizontal='left' if j == 1 else 'center',
                                    vertical='bottom', wrap_text=True)
            h.border = Border(top=thin if r == 3 else None,
                              bottom=thin if r == hdr_rows[-1][0] else None)
    if two:                                    # merge each group across its sub-columns
        j = 2
        while j <= ncol:
            k = j
            while k + 1 <= ncol and top[k] == top[j - 1]:
                k += 1
            if k > j and top[j - 1]:
                ws.merge_cells(start_row=3, start_column=j, end_row=3, end_column=k)
            j = k + 1

    for i, row in enumerate(T.itertuples(index=False, name=None), start=body0):
        label = '' if pd.isna(row[0]) else str(row[0])
        is_sub = label[:1].isspace()
        for j, v in enumerate(row, start=1):
            cell = ws.cell(row=i, column=j)
            if j == 1:
                cell.value = label.strip()
                cell.alignment = Alignment(horizontal='left', indent=2 if is_sub else 0)
                cell.font = Font(name='Arial', size=9, bold=bold_sections and not is_sub)
                continue
            num, fmt = _as_number(v)
            if num is not None:
                cell.value = num
                cell.number_format = fmt
            else:
                cell.value = '' if (v is None or (isinstance(v, float) and not np.isfinite(v))) \
                    else str(v)
            cell.font = Font(name='Arial', size=9)
            cell.alignment = Alignment(horizontal='center')
    last = body0 + len(T) - 1
    for j in range(1, ncol + 1):
        ws.cell(row=last, column=j).border = Border(bottom=thin)

    if footnote:
        ws.cell(row=last + 2, column=1, value=footnote)
        ws.merge_cells(start_row=last + 2, start_column=1, end_row=last + 2, end_column=ncol)
        f = ws.cell(row=last + 2, column=1)
        f.font = Font(name='Arial', size=8, italic=True)
        f.alignment = Alignment(wrap_text=True, vertical='top')
        ws.row_dimensions[last + 2].height = 12.5 * (len(footnote) // int(width_chars) + 1)

    ws.column_dimensions['A'].width = label_width
    for j in range(2, ncol + 1):
        ws.column_dimensions[get_column_letter(j)].width = col_width
    ws.freeze_panes = ws.cell(row=body0, column=2)
    wb.save(path)
    return path
