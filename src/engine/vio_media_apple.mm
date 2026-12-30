#include "ooovio/vio_media.h"

#define FVector Carbon_FVector
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#undef FVector

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unistd.h>

namespace ooovio {

bool DecodeVideoFileHardware(const std::string& file_path,
                             std::vector<FVioVideoFrame>& out_frames,
                             float& out_fps,
                             int max_frames) {
    out_frames.clear();
    if (file_path.empty() || max_frames <= 0) return false;

    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:file_path.c_str()];
        if (!nsPath) return false;
        NSURL* url = [NSURL fileURLWithPath:nsPath];
        if (!url) return false;

        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];
        if (!asset) return false;

        __block NSArray<AVAssetTrack*>* videoTracks = nil;
        dispatch_semaphore_t trackSem = dispatch_semaphore_create(0);
        [asset loadTracksWithMediaType:AVMediaTypeVideo
                     completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError* /*error*/) {
                         videoTracks = tracks;
                         dispatch_semaphore_signal(trackSem);
                     }];
        dispatch_semaphore_wait(trackSem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC));

        if (!videoTracks || [videoTracks count] == 0) return false;
        AVAssetTrack* track = [videoTracks objectAtIndex:0];

        __block float nominalRate = 30.0f;
        dispatch_semaphore_t rateSem = dispatch_semaphore_create(0);
        [track loadValuesAsynchronouslyForKeys:@[@"nominalFrameRate"] completionHandler:^{
            NSError* propErr = nil;
            if ([track statusOfValueForKey:@"nominalFrameRate" error:&propErr] == AVKeyValueStatusLoaded) {
                float r = [track nominalFrameRate];
                if (r > 0.5f && std::isfinite(r)) nominalRate = r;
            }
            dispatch_semaphore_signal(rateSem);
        }];
        dispatch_semaphore_wait(rateSem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));
        out_fps = nominalRate;

        NSError* readerErr = nil;
        AVAssetReader* reader = [[AVAssetReader alloc] initWithAsset:asset error:&readerErr];
        if (!reader || readerErr) return false;

        NSDictionary* outputSettings = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
        };
        AVAssetReaderTrackOutput* output =
            [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:outputSettings];
        output.alwaysCopiesSampleData = NO;
        if (![reader canAddOutput:output]) return false;
        [reader addOutput:output];
        if (![reader startReading]) return false;

        while ([reader status] == AVAssetReaderStatusReading &&
               static_cast<int>(out_frames.size()) < max_frames) {
            CMSampleBufferRef sample = [output copyNextSampleBuffer];
            if (!sample) break;

            CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sample);
            if (imgBuf) {
                CVPixelBufferLockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
                const size_t w = CVPixelBufferGetWidth(imgBuf);
                const size_t h = CVPixelBufferGetHeight(imgBuf);
                const size_t bpr = CVPixelBufferGetBytesPerRow(imgBuf);
                const uint8_t* srcBase =
                    static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(imgBuf));
                if (srcBase && w > 0 && h > 0) {
                    FVioVideoFrame frame;
                    frame.Width = static_cast<int32>(w);
                    frame.Height = static_cast<int32>(h);
                    frame.RGBA8.resize(w * h * 4u);
                    for (size_t y = 0; y < h; ++y) {
                        const uint8_t* row = srcBase + y * bpr;
                        uint8_t* dst = frame.RGBA8.data() + y * w * 4u;
                        for (size_t x = 0; x < w; ++x) {
                            dst[x * 4 + 0] = row[x * 4 + 2]; // R
                            dst[x * 4 + 1] = row[x * 4 + 1]; // G
                            dst[x * 4 + 2] = row[x * 4 + 0]; // B
                            dst[x * 4 + 3] = 255u;           // A
                        }
                    }
                    out_frames.push_back(std::move(frame));
                }
                CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
            }
            CFRelease(sample);
        }

        [reader cancelReading];
        return !out_frames.empty();
    }
}

bool EncodeTestMp4VideoHardware(const std::string& out_mp4_path,
                                const std::vector<FVioVideoFrame>& frames,
                                float fps) {
    if (out_mp4_path.empty() || frames.empty()) return false;
    const int32 w = frames[0].Width;
    const int32 h = frames[0].Height;
    if (w <= 0 || h <= 0) return false;
    const float safeFps = std::max(1.0f, fps);

    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:out_mp4_path.c_str()];
        if (!nsPath) return false;
        [[NSFileManager defaultManager] removeItemAtPath:nsPath error:nil];
        NSURL* url = [NSURL fileURLWithPath:nsPath];

        NSError* err = nil;
        AVAssetWriter* writer = [[AVAssetWriter alloc] initWithURL:url
                                                          fileType:AVFileTypeMPEG4
                                                             error:&err];
        if (!writer || err) return false;

        NSDictionary* videoSettings = @{
            AVVideoCodecKey : AVVideoCodecTypeH264,
            AVVideoWidthKey : @(w),
            AVVideoHeightKey : @(h),
            AVVideoCompressionPropertiesKey : @{
                AVVideoAverageBitRateKey : @(2000000),
                AVVideoMaxKeyFrameIntervalKey : @(1)
            }
        };
        AVAssetWriterInput* input =
            [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                               outputSettings:videoSettings];
        input.expectsMediaDataInRealTime = NO;

        NSDictionary* adaptorAttrs = @{
            (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
            (NSString*)kCVPixelBufferWidthKey : @(w),
            (NSString*)kCVPixelBufferHeightKey : @(h)
        };
        AVAssetWriterInputPixelBufferAdaptor* adaptor =
            [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                                                             sourcePixelBufferAttributes:adaptorAttrs];

        if (![writer canAddInput:input]) return false;
        [writer addInput:input];
        if (![writer startWriting]) return false;
        [writer startSessionAtSourceTime:kCMTimeZero];

        const int32_t timescale = static_cast<int32_t>(std::llround(safeFps * 1000.0f));
        for (size_t i = 0; i < frames.size(); ++i) {
            const FVioVideoFrame& fr = frames[i];
            if (fr.Width != w || fr.Height != h ||
                fr.RGBA8.size() < static_cast<size_t>(w) * static_cast<size_t>(h) * 4u) {
                continue;
            }

            int waitCount = 0;
            while (![input isReadyForMoreMediaData] && waitCount < 2000) {
                usleep(1000);
                ++waitCount;
            }
            if (![input isReadyForMoreMediaData]) break;

            CVPixelBufferRef pxBuf = nullptr;
            CVReturn cvrc = kCVReturnError;
            if (adaptor.pixelBufferPool) {
                cvrc = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault,
                                                          adaptor.pixelBufferPool,
                                                          &pxBuf);
            } else {
                cvrc = CVPixelBufferCreate(kCFAllocatorDefault,
                                           static_cast<size_t>(w),
                                           static_cast<size_t>(h),
                                           kCVPixelFormatType_32BGRA,
                                           nullptr,
                                           &pxBuf);
            }
            if (cvrc != kCVReturnSuccess || !pxBuf) break;

            CVPixelBufferLockBaseAddress(pxBuf, 0);
            uint8_t* dstBase = static_cast<uint8_t*>(CVPixelBufferGetBaseAddress(pxBuf));
            const size_t bpr = CVPixelBufferGetBytesPerRow(pxBuf);
            for (int32 y = 0; y < h; ++y) {
                const uint8_t* srcRow = fr.RGBA8.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
                uint8_t* dstRow = dstBase + static_cast<size_t>(y) * bpr;
                for (int32 x = 0; x < w; ++x) {
                    dstRow[x * 4 + 0] = srcRow[x * 4 + 2]; // B
                    dstRow[x * 4 + 1] = srcRow[x * 4 + 1]; // G
                    dstRow[x * 4 + 2] = srcRow[x * 4 + 0]; // R
                    dstRow[x * 4 + 3] = srcRow[x * 4 + 3]; // A
                }
            }
            CVPixelBufferUnlockBaseAddress(pxBuf, 0);

            CMTime pts = CMTimeMake(static_cast<int64_t>(i) * 1000LL, timescale);
            BOOL ok = [adaptor appendPixelBuffer:pxBuf withPresentationTime:pts];
            CVPixelBufferRelease(pxBuf);
            if (!ok) break;
        }

        [input markAsFinished];
        dispatch_semaphore_t doneSem = dispatch_semaphore_create(0);
        [writer finishWritingWithCompletionHandler:^{
            dispatch_semaphore_signal(doneSem);
        }];
        dispatch_semaphore_wait(doneSem, dispatch_time(DISPATCH_TIME_NOW, 10LL * NSEC_PER_SEC));
        return writer.status == AVAssetWriterStatusCompleted;
    }
}

} // namespace ooovio
