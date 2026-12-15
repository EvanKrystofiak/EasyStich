// EasyStitch launcher: starts the Python program behind EasyStitch, which opens its own Edge or
// Chrome "app" window. If EasyStitch is already running, this only opens another window.
// The Python to use is the first line of config\python.txt.
// Build with launcher\build_launcher.bat (uses the .NET Framework compiler that ships with Windows).
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("EasyStitch")]
[assembly: AssemblyDescription("Opens EasyStitch, the EM mosaic stitcher, in its own window")]
[assembly: AssemblyProduct("EasyStitch")]
[assembly: AssemblyCopyright("Copyright © 2026 Evan Krystofiak")]
[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyFileVersion("0.1.0.0")]

static class Launcher
{
    [STAThread]
    static int Main()
    {
        string dir = AppDomain.CurrentDomain.BaseDirectory;
        string setting = Path.Combine(dir, @"config\python.txt");
        if (!File.Exists(Path.Combine(dir, @"emstitch\ui\server.py")))
            return Fail("The program files were not found next to EasyStitch.exe.\n\nKeep EasyStitch.exe inside the emstitch folder. To start it from elsewhere, make a shortcut to it.");
        string python = "";
        try { python = File.ReadAllLines(setting)[0].Trim().Trim('"'); }
        catch (Exception) { }
        if (!File.Exists(python))
            return Fail("Python was not found" + (python == "" ? "." : " at:\n" + python) + "\n\nWrite the full path of pythonw.exe on the first line of:\n" + setting);
        try
        {
            var psi = new ProcessStartInfo(python, "-m emstitch.ui");
            psi.WorkingDirectory = dir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            using (Process p = Process.Start(psi))
            {
                // It keeps running when all is well, or ends with code 0 if another copy was already open.
                if (p.WaitForExit(20000) && p.ExitCode != 0)
                    return Fail("EasyStitch could not start. Details are in:\n" + Path.Combine(dir, @"config\easystitch.log"));
            }
        }
        catch (Exception e)
        {
            return Fail("EasyStitch could not start:\n" + e.Message);
        }
        return 0;
    }

    static int Fail(string text)
    {
        MessageBox.Show(text, "EasyStitch", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
