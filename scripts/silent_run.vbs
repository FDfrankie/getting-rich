Option Explicit
Dim shell, cmd, waitFlag
Set shell = CreateObject("WScript.Shell")
If WScript.Arguments.Count >= 1 Then
    cmd = WScript.Arguments(0)
    waitFlag = True
    If WScript.Arguments.Count >= 2 Then
        If LCase(WScript.Arguments(1)) = "nowait" Then waitFlag = False
    End If
    shell.Run cmd, 0, waitFlag
End If
