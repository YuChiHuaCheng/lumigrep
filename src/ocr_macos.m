#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <ImageIO/ImageIO.h>
#include <stdlib.h>
#include <string.h>

static char *run_vision_ocr_on_cgimage(CGImageRef cgImage, int fast_mode) {
    if (cgImage == NULL) {
        return NULL;
    }

    __block NSMutableArray<NSString *> *lines = [NSMutableArray array];
    VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] initWithCompletionHandler:^(VNRequest *req, NSError *err) {
        if (err != nil || req.results == nil) {
            return;
        }
        for (VNRecognizedTextObservation *obs in req.results) {
            NSArray<VNRecognizedText *> *top = [obs topCandidates:1];
            if (top.count > 0 && top[0].string.length > 0) {
                [lines addObject:top[0].string];
            }
        }
    }];

    request.recognitionLevel = fast_mode ? VNRequestTextRecognitionLevelFast : VNRequestTextRecognitionLevelAccurate;
    request.usesLanguageCorrection = YES;
    request.recognitionLanguages = @[@"zh-Hans", @"zh-Hant", @"en-US"];

    NSDictionary *options = @{};
    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithCGImage:cgImage options:options];
    NSError *performErr = nil;
    BOOL ok = [handler performRequests:@[request] error:&performErr];
    if (!ok) {
        return NULL;
    }

    NSString *joined = [lines componentsJoinedByString:@"\n"];
    const char *utf8 = [joined UTF8String];
    if (utf8 == NULL) {
        return NULL;
    }
    return strdup(utf8);
}

char *lumigrep_macos_ocr_file(const char *path_utf8, int fast_mode) {
    if (path_utf8 == NULL) {
        return NULL;
    }
    @autoreleasepool {
        NSString *nsPath = [NSString stringWithUTF8String:path_utf8];
        if (nsPath == nil) {
            return NULL;
        }
        NSURL *url = [NSURL fileURLWithPath:nsPath];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
        if (src == NULL) {
            return NULL;
        }
        CGImageRef cgImg = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (cgImg == NULL) {
            return NULL;
        }
        char *res = run_vision_ocr_on_cgimage(cgImg, fast_mode);
        CGImageRelease(cgImg);
        return res;
    }
}

char *lumigrep_macos_ocr_bytes(const unsigned char *data, size_t len, int fast_mode) {
    if (data == NULL || len == 0) {
        return NULL;
    }
    @autoreleasepool {
        NSData *nsData = [NSData dataWithBytesNoCopy:(void *)data length:len freeWhenDone:NO];
        CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)nsData, NULL);
        if (src == NULL) {
            return NULL;
        }
        CGImageRef cgImg = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (cgImg == NULL) {
            return NULL;
        }
        char *res = run_vision_ocr_on_cgimage(cgImg, fast_mode);
        CGImageRelease(cgImg);
        return res;
    }
}

void lumigrep_free_cstr(char *ptr) {
    if (ptr != NULL) {
        free(ptr);
    }
}
