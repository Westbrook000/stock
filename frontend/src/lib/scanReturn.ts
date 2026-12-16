export interface ScanReturnLocation {
  pathname: string;
  search: string;
  scrollY: number;
}

export interface ScanReturnLocationState {
  fromScan?: ScanReturnLocation;
}

export interface ScanRestoreLocationState {
  scanScrollY?: number;
}
