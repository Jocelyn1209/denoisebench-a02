' A02 one-click demo launcher: start Flask hidden, reuse the running server and open the browser.
Option Explicit

Dim fso, shell, baseDir, ret, found, attempt, port, savedPort

Set fso = CreateObject("Scripting.FileSystemObject")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)

Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = baseDir

ret = shell.Run("cmd /c where pythonw >nul 2>nul", 0, True)
If ret <> 0 Then
  MsgBox "未找到 pythonw.exe。请先安装 Python，或运行“启动演示.bat”查看详细错误。", vbExclamation, "A02 启动器"
  WScript.Quit 1
End If

On Error Resume Next
shell.Run "pythonw.exe app.py", 0, False
If Err.Number <> 0 Then
  MsgBox "启动失败：" & Err.Description & vbCrLf & "请运行“启动演示.bat”查看详细错误。", vbCritical, "A02 启动器"
  WScript.Quit 1
End If
Err.Clear
On Error GoTo 0

found = False
For attempt = 1 To 16
  If found Then Exit For
  WScript.Sleep 500
  For port = 5000 To 5010
    If IsA02(port) Then
      found = True
      Exit For
    End If
  Next
  If Not found Then
    ' 5000-5010 全被占用时 app.py 会改用临时端口，端口记录在 runtime/server.json
    savedPort = SavedPort()
    If savedPort > 0 And (savedPort < 5000 Or savedPort > 5010) Then
      If IsA02(savedPort) Then found = True
    End If
  End If
Next

If Not found Then
  MsgBox "服务未能在 8 秒内就绪。" & vbCrLf & "请运行“启动演示.bat”查看错误信息，或检查 runtime\app.log。", vbCritical, "A02 启动器"
End If

Function IsA02(port)
  Dim req
  IsA02 = False
  On Error Resume Next
  Set req = CreateObject("MSXML2.XMLHTTP")
  req.Open "GET", "http://127.0.0.1:" & port & "/api/health", False
  req.Send
  If Err.Number = 0 And req.Status = 200 Then
    ' 只校验服务标识，避免每次升级版本号都要改脚本
    If InStr(req.responseText, """service"":""A02""") > 0 Then IsA02 = True
  End If
  Err.Clear
  On Error GoTo 0
End Function

Function SavedPort()
  Dim stream, text, regex, matches
  SavedPort = 0
  On Error Resume Next
  Set stream = fso.OpenTextFile(baseDir & "\runtime\server.json", 1)
  If Err.Number = 0 Then
    text = stream.ReadAll
    stream.Close
    Set regex = CreateObject("VBScript.RegExp")
    regex.Pattern = """port"":\s*([0-9]+)"
    If regex.Test(text) Then
      Set matches = regex.Execute(text)
      SavedPort = CLng(matches(0).SubMatches(0))
    End If
  End If
  Err.Clear
  On Error GoTo 0
End Function
