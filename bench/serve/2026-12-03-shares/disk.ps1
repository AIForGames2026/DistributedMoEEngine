# Prints each file's size and the bytes it takes on disk (GetCompressedFileSizeW counts only allocated ranges of a sparse file).
param([string]$Folder)
Add-Type -Namespace W -Name K -MemberDefinition '[DllImport("kernel32.dll", CharSet = CharSet.Unicode)] public static extern uint GetCompressedFileSizeW(string p, out uint hi);'
Get-ChildItem $Folder -File | ForEach-Object {
    $hi = [uint32]0
    $lo = [W.K]::GetCompressedFileSizeW($_.FullName, [ref]$hi)
    "{0,-48} size {1,14:N0}  on disk {2,14:N0}" -f $_.Name, $_.Length, ([uint64]$hi * 4294967296 + $lo)
}
