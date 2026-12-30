#ifdef _WIN32

#include "ooovio/vio_media.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace ooovio {

namespace {

struct ScopedComAndMf {
    bool com_uninit = false;
    bool mf_ok = false;

    ScopedComAndMf() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        com_uninit = (hr == S_OK || hr == S_FALSE);
        mf_ok = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_FULL));
    }
    ~ScopedComAndMf() {
        if (mf_ok) MFShutdown();
        if (com_uninit) CoUninitialize();
    }
};

std::wstring Utf8ToWideMedia(const std::string& s) {
    if (s.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (needed <= 1) return {};
    std::wstring out(static_cast<size_t>(needed - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), needed);
    return out;
}

} // namespace

bool DecodeVideoFileHardware(const std::string& file_path,
                             std::vector<FVioVideoFrame>& out_frames,
                             float& out_fps,
                             int max_frames) {
    out_frames.clear();
    if (file_path.empty() || max_frames <= 0) return false;

    ScopedComAndMf env;
    if (!env.mf_ok) return false;

    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(&attrs, 2))) return false;
    attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);

    std::wstring wpath = Utf8ToWideMedia(file_path);
    ComPtr<IMFSourceReader> reader;
    if (FAILED(MFCreateSourceReaderFromURL(wpath.c_str(), attrs.Get(), &reader))) return false;

    reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE);
    reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), TRUE);

    ComPtr<IMFMediaType> out_type;
    if (FAILED(MFCreateMediaType(&out_type))) return false;
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    if (FAILED(reader->SetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                           nullptr, out_type.Get()))) {
        return false;
    }

    ComPtr<IMFMediaType> cur_type;
    if (FAILED(reader->GetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                           &cur_type))) {
        return false;
    }

    UINT32 w = 0, h = 0;
    if (FAILED(MFGetAttributeSize(cur_type.Get(), MF_MT_FRAME_SIZE, &w, &h)) || w == 0 || h == 0) {
        return false;
    }

    UINT32 fps_num = 30, fps_den = 1;
    if (SUCCEEDED(MFGetAttributeRatio(cur_type.Get(), MF_MT_FRAME_RATE, &fps_num, &fps_den)) &&
        fps_num > 0 && fps_den > 0) {
        out_fps = static_cast<float>(fps_num) / static_cast<float>(fps_den);
    } else {
        out_fps = 30.0f;
    }

    UINT32 default_stride_u32 = w * 4u;
    cur_type->GetUINT32(MF_MT_DEFAULT_STRIDE, &default_stride_u32);
    int32_t stride = static_cast<int32_t>(default_stride_u32);
    if (stride == 0) stride = static_cast<int32_t>(w * 4u);

    while (static_cast<int>(out_frames.size()) < max_frames) {
        DWORD stream_idx = 0, flags = 0;
        LONGLONG timestamp = 0;
        ComPtr<IMFSample> sample;
        HRESULT hr = reader->ReadSample(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                        0, &stream_idx, &flags, &timestamp, &sample);
        if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) break;
        if (!sample) continue;

        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(&buf))) continue;

        BYTE* data = nullptr;
        DWORD max_len = 0, cur_len = 0;
        if (FAILED(buf->Lock(&data, &max_len, &cur_len)) || !data) continue;

        const size_t abs_stride = static_cast<size_t>(std::abs(stride));
        if (cur_len >= abs_stride * h) {
            FVioVideoFrame frame;
            frame.Width = static_cast<int32>(w);
            frame.Height = static_cast<int32>(h);
            frame.RGBA8.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
            for (UINT32 y = 0; y < h; ++y) {
                const UINT32 src_y = (stride >= 0) ? y : (h - 1u - y);
                const uint8_t* src_row = data + static_cast<size_t>(src_y) * abs_stride;
                uint8_t* dst_row = frame.RGBA8.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
                for (UINT32 x = 0; x < w; ++x) {
                    dst_row[x * 4 + 0] = src_row[x * 4 + 2]; // R
                    dst_row[x * 4 + 1] = src_row[x * 4 + 1]; // G
                    dst_row[x * 4 + 2] = src_row[x * 4 + 0]; // B
                    dst_row[x * 4 + 3] = 255u;               // A
                }
            }
            out_frames.push_back(std::move(frame));
        }
        buf->Unlock();
    }

    return !out_frames.empty();
}

bool EncodeTestMp4VideoHardware(const std::string& out_mp4_path,
                                const std::vector<FVioVideoFrame>& frames,
                                float fps) {
    if (out_mp4_path.empty() || frames.empty()) return false;
    const int32 w = frames[0].Width;
    const int32 h = frames[0].Height;
    if (w <= 0 || h <= 0) return false;
    const UINT32 uw = static_cast<UINT32>(w);
    const UINT32 uh = static_cast<UINT32>(h);
    const UINT32 fps_num = static_cast<UINT32>(std::max(1, static_cast<int>(std::llround(std::max(1.0f, fps) * 1000.0f))));
    const UINT32 fps_den = 1000u;

    ScopedComAndMf env;
    if (!env.mf_ok) return false;

    std::wstring wpath = Utf8ToWideMedia(out_mp4_path);
    DeleteFileW(wpath.c_str());

    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(&attrs, 2))) return false;
    attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);
    attrs->SetGUID(MF_TRANSCODE_CONTAINERTYPE, MFTranscodeContainerType_MPEG4);

    ComPtr<IMFSinkWriter> writer;
    if (FAILED(MFCreateSinkWriterFromURL(wpath.c_str(), nullptr, attrs.Get(), &writer))) return false;

    // Output H.264 stream
    ComPtr<IMFMediaType> out_type;
    if (FAILED(MFCreateMediaType(&out_type))) return false;
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    out_type->SetUINT32(MF_MT_AVG_BITRATE, 2000000u);
    out_type->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(out_type.Get(), MF_MT_FRAME_SIZE, uw, uh);
    MFSetAttributeRatio(out_type.Get(), MF_MT_FRAME_RATE, fps_num, fps_den);
    MFSetAttributeRatio(out_type.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);

    DWORD stream_idx = 0;
    if (FAILED(writer->AddStream(out_type.Get(), &stream_idx))) return false;

    // Input RGB32 (BGRX) stream
    ComPtr<IMFMediaType> in_type;
    if (FAILED(MFCreateMediaType(&in_type))) return false;
    in_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    in_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    in_type->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    in_type->SetUINT32(MF_MT_DEFAULT_STRIDE, uw * 4u);
    MFSetAttributeSize(in_type.Get(), MF_MT_FRAME_SIZE, uw, uh);
    MFSetAttributeRatio(in_type.Get(), MF_MT_FRAME_RATE, fps_num, fps_den);
    MFSetAttributeRatio(in_type.Get(), MF_MT_PIXEL_ASPECT_RATIO, 1, 1);

    if (FAILED(writer->SetInputMediaType(stream_idx, in_type.Get(), nullptr))) return false;
    if (FAILED(writer->BeginWriting())) return false;

    const LONGLONG frame_dur = static_cast<LONGLONG>(10000000.0 / std::max(1.0f, fps));
    const DWORD frame_bytes = uw * uh * 4u;

    for (size_t i = 0; i < frames.size(); ++i) {
        const FVioVideoFrame& fr = frames[i];
        if (fr.Width != w || fr.Height != h || fr.RGBA8.size() < frame_bytes) continue;

        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(MFCreateMemoryBuffer(frame_bytes, &buf))) return false;
        BYTE* dst_ptr = nullptr;
        if (FAILED(buf->Lock(&dst_ptr, nullptr, nullptr)) || !dst_ptr) return false;

        // Top-down BGRX write
        for (int32 y = 0; y < h; ++y) {
            const uint8_t* src_row = fr.RGBA8.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
            uint8_t* dst_row = dst_ptr + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
            for (int32 x = 0; x < w; ++x) {
                dst_row[x * 4 + 0] = src_row[x * 4 + 2]; // B
                dst_row[x * 4 + 1] = src_row[x * 4 + 1]; // G
                dst_row[x * 4 + 2] = src_row[x * 4 + 0]; // R
                dst_row[x * 4 + 3] = 255u;               // X/A
            }
        }
        buf->Unlock();
        buf->SetCurrentLength(frame_bytes);

        ComPtr<IMFSample> sample;
        if (FAILED(MFCreateSample(&sample))) return false;
        sample->AddBuffer(buf.Get());
        sample->SetSampleTime(static_cast<LONGLONG>(i) * frame_dur);
        sample->SetSampleDuration(frame_dur);

        if (FAILED(writer->WriteSample(stream_idx, sample.Get()))) return false;
    }

    return SUCCEEDED(writer->Finalize());
}

} // namespace ooovio

#endif
