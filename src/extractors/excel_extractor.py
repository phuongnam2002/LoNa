from typing import List, Dict, Tuple, Optional
import openpyxl


def get_merged_cell_value(ws, row: int, col: int, merged_ranges) -> Optional[str]:
    cell = ws.cell(row=row, column=col)

    for merged_range in merged_ranges:
        if cell.coordinate in merged_range:
            min_col, min_row, max_col, max_row = merged_range.bounds
            top_left_cell = ws.cell(row=min_row, column=min_col)
            return top_left_cell.value

    return cell.value


def parse_excel_headers(
        ws,
        header_row_start: int = 4,
        header_row_end: int = 5
) -> List[str]:
    headers = []

    for col in range(1, ws.max_column + 1):
        main_value = ws.cell(row=header_row_start, column=col).value

        sub_value = ws.cell(row=header_row_end, column=col).value

        if main_value:
            main_header = str(main_value).strip()

            if sub_value and str(sub_value).strip():
                sub_header = str(sub_value).strip()
                headers.append(f"{main_header} - {sub_header}")
            else:
                headers.append(main_header)
        elif sub_value and str(sub_value).strip():
            # Get the parent header from previous
            parent_value = ws.cell(row=header_row_start, column=col - 1).value
            if parent_value:
                parent_header = str(parent_value).strip()
                sub_header = str(sub_value).strip()
                headers.append(f"{parent_header} - {sub_header}")
            else:
                headers.append(str(sub_value).strip())

    return headers


def parse_excel_to_structured(
        file_path: str,
        header_row_start: int = 4,
        header_row_end: int = 5,
        data_row_start: int = 6
) -> Tuple[List[str], List[Dict]]:
    wb = openpyxl.load_workbook(file_path)
    ws = wb.active

    headers = parse_excel_headers(ws, header_row_start, header_row_end)

    rows_data = []
    for row_idx in range(data_row_start, ws.max_row + 1):
        row_dict = {}
        for col_idx in range(1, len(headers) + 1):
            header = headers[col_idx - 1] if col_idx <= len(headers) else f"Col{col_idx}"
            cell_value = ws.cell(row=row_idx, column=col_idx).value

            if cell_value:
                if isinstance(cell_value, str) and cell_value.startswith('='):
                    if col_idx == 1:  # STT column
                        row_dict[header] = str(row_idx - data_row_start + 1)
                    else:
                        row_dict[header] = str(cell_value).strip()
                else:
                    row_dict[header] = str(cell_value).strip()
            else:
                row_dict[header] = None

        if len(headers) > 1 and row_dict.get(headers[1]):
            rows_data.append(row_dict)

    wb.close()
    return headers, rows_data
