using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Security.Cryptography;

public static class WindowsInstallerMetadata
{
    private const int MaxEntries = 4096;
    private const int MaxDepth = 8;
    private const long MaxSize = 256 * 1024 * 1024;
    private const int ShareDenyWrite = 0x20;
    private const int ShareExclusive = 0x10;

    public static string FingerprintMsi(string path, bool expectSigned)
    {
        StgOpenStorage(path, IntPtr.Zero, ShareDenyWrite, IntPtr.Zero, 0, out var storage);
        try
        {
            using var transcript = new MemoryStream();
            using var writer = new BinaryWriter(transcript);
            storage.Stat(out var root, 1);
            int count = 0;
            long size = 0;
            bool signature = WriteStorage(storage, root, writer, 0, ref count, ref size);
            if (signature != expectSigned)
                throw new InvalidDataException("MSI signature streams did not match the expected signing state.");

            return Convert.ToHexString(SHA256.HashData(transcript.ToArray()));
        }
        finally
        {
            Marshal.ReleaseComObject(storage);
        }
    }

    public static string HashEmbeddedMsi(string setupPath, long expectedSize)
    {
        if (expectedSize <= 0 || expectedSize > MaxSize)
            throw new InvalidDataException("The embedded MSI would exceed the verification bounds.");

        // LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE | LOAD_LIBRARY_AS_IMAGE_RESOURCE. Only resources are mapped.
        var module = LoadLibraryExW(setupPath, IntPtr.Zero, 0x60);
        if (module == IntPtr.Zero)
            throw new Win32Exception(Marshal.GetLastWin32Error());

        try
        {
            var resource = FindResourceExW(module, new IntPtr(10), new IntPtr(101), 1033);
            if (resource == IntPtr.Zero)
                throw new Win32Exception(Marshal.GetLastWin32Error());
            if (SizeofResource(module, resource) != expectedSize)
                throw new InvalidDataException("The setup EXE embeds an MSI of a different size.");
            var data = LockResource(LoadResource(module, resource));
            if (data == IntPtr.Zero)
                throw new Win32Exception(Marshal.GetLastWin32Error());

            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            var buffer = new byte[65536];
            for (int offset = 0; offset < expectedSize;)
            {
                int count = (int)Math.Min(buffer.Length, expectedSize - offset);
                Marshal.Copy(IntPtr.Add(data, offset), buffer, 0, count);
                hash.AppendData(buffer, 0, count);
                offset += count;
            }
            return Convert.ToHexString(hash.GetHashAndReset());
        }
        finally
        {
            FreeLibrary(module);
        }
    }

    private static bool WriteStorage(IStorage storage, STATSTG stat, BinaryWriter writer, int depth,
        ref int count, ref long size)
    {
        if (depth >= MaxDepth)
            throw new InvalidDataException("MSI storage nesting exceeds the verification limit.");

        writer.Write(stat.clsid.ToByteArray());
        writer.Write(stat.grfStateBits);
        var entries = new List<STATSTG>();
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        bool signature = false;
        bool extendedSignature = false;
        storage.EnumElements(0, IntPtr.Zero, 0, out var reader);
        try
        {
            int result;
            while ((result = reader.Next(1, out var entry, IntPtr.Zero)) == 0)
            {
                if (++count > MaxEntries || string.IsNullOrEmpty(entry.pwcsName) || !names.Add(entry.pwcsName))
                    throw new InvalidDataException("MSI storage contains too many entries or has duplicate or empty names.");

                // Only the two root Authenticode streams can be added during signing.
                if (depth == 0 && entry.type == 2 && entry.pwcsName == "\u0005DigitalSignature")
                    signature = true;
                else if (depth == 0 && entry.type == 2 && entry.pwcsName == "\u0005MsiDigitalSignatureEx")
                    extendedSignature = true;
                else
                    entries.Add(entry);
            }
            Marshal.ThrowExceptionForHR(result);
        }
        finally
        {
            Marshal.ReleaseComObject(reader);
        }
        if (extendedSignature && !signature)
            throw new InvalidDataException("MSI has an extended Authenticode stream without a signature.");

        entries.Sort((left, right) => StringComparer.Ordinal.Compare(left.pwcsName, right.pwcsName));
        writer.Write(entries.Count);
        foreach (var entry in entries)
        {
            writer.Write(entry.pwcsName.Length);
            foreach (char character in entry.pwcsName)
                writer.Write((ushort)character);
            writer.Write(entry.type);
            if (entry.type == 1)
            {
                storage.OpenStorage(entry.pwcsName, IntPtr.Zero, ShareExclusive, IntPtr.Zero, 0, out var child);
                try { WriteStorage(child, entry, writer, depth + 1, ref count, ref size); }
                finally { Marshal.ReleaseComObject(child); }
            }
            else if (entry.type == 2)
            {
                if (entry.cbSize < 0 || entry.cbSize > MaxSize - size)
                    throw new InvalidDataException("MSI stream bytes exceed the verification limit.");
                size += entry.cbSize;
                writer.Write(entry.cbSize);
                storage.OpenStream(entry.pwcsName, IntPtr.Zero, ShareExclusive, 0, out var stream);
                try { writer.Write(HashStream(stream, entry.cbSize)); }
                finally { Marshal.ReleaseComObject(stream); }
            }
            else
            {
                throw new InvalidDataException($"Unsupported MSI storage entry type {entry.type}.");
            }
        }
        return signature;
    }

    private static byte[] HashStream(IStream stream, long size)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[65536];
        IntPtr bytesRead = Marshal.AllocHGlobal(sizeof(int));
        try
        {
            while (size != 0)
            {
                int wanted = (int)Math.Min(buffer.Length, size);
                stream.Read(buffer, wanted, bytesRead);
                if (Marshal.ReadInt32(bytesRead) != wanted)
                    throw new EndOfStreamException("The MSI compound stream ended early.");
                hash.AppendData(buffer, 0, wanted);
                size -= wanted;
            }
            return hash.GetHashAndReset();
        }
        finally
        {
            Marshal.FreeHGlobal(bytesRead);
        }
    }

    [DllImport("ole32.dll", ExactSpelling = true, CharSet = CharSet.Unicode, PreserveSig = false)]
    private static extern void StgOpenStorage(string path, IntPtr priority, int mode, IntPtr exclude,
        int reserved, out IStorage storage);

    [ComImport, Guid("0000000B-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IStorage
    {
        // Unused entries retain their original COM vtable slots.
        void CreateStream();
        void OpenStream([MarshalAs(UnmanagedType.LPWStr)] string name, IntPtr reserved1, int mode,
            int reserved2, out IStream stream);
        void CreateStorage();
        void OpenStorage([MarshalAs(UnmanagedType.LPWStr)] string name, IntPtr priority, int mode,
            IntPtr exclude, int reserved, out IStorage storage);
        void CopyTo();
        void MoveElementTo();
        void Commit();
        void Revert();
        void EnumElements(int reserved1, IntPtr reserved2, int reserved3, out IEnumStatStg entries);
        void DestroyElement();
        void RenameElement();
        void SetElementTimes();
        void SetClass();
        void SetStateBits();
        void Stat(out STATSTG stat, int flags);
    }

    [ComImport, Guid("0000000D-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IEnumStatStg
    {
        [PreserveSig] int Next(int count, out STATSTG entry, IntPtr fetched);
    }

    [DllImport("kernel32.dll", ExactSpelling = true, CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr LoadLibraryExW(string path, IntPtr file, int flags);
    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern IntPtr FindResourceExW(IntPtr module, IntPtr type, IntPtr name, ushort language);
    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern uint SizeofResource(IntPtr module, IntPtr resource);
    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern IntPtr LoadResource(IntPtr module, IntPtr resource);
    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern IntPtr LockResource(IntPtr resource);
    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern bool FreeLibrary(IntPtr module);
}
