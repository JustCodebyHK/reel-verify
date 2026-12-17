import 'dart:async';
import 'dart:convert';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:http/http.dart' as http;
import 'package:material_ui/material_ui.dart';
import 'package:share_handler/share_handler.dart';

void main() => runApp(const ReelVerifierApp());

class ReelVerifierApp extends StatelessWidget {
  const ReelVerifierApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Reel Authenticity Verifier',
      theme: ThemeData.dark(useMaterial3: true),
      home: const VerifierHomeScreen(),
    );
  }
}

class VerifierHomeScreen extends StatefulWidget {
  const VerifierHomeScreen({super.key});

  @override
  State<VerifierHomeScreen> createState() => _VerifierHomeScreenState();
}

class _VerifierHomeScreenState extends State<VerifierHomeScreen> {
  // Override for local development, for example:
  // flutter run --dart-define=API_BASE_URL=http://localhost:8000
  static const String backendBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'https://reel-verify.onrender.com',
  );

  StreamSubscription<SharedMedia>? _intentSub;
  final TextEditingController _urlController = TextEditingController();
  bool _loading = false;
  String? _error;
  Map<String, dynamic>? _report;

  @override
  void initState() {
    super.initState();
    _initShareIntent();
  }

  Future<void> _initShareIntent() async {
    // The share_handler plugin only has Android/iOS platform channels. Calling
    // it on Flutter web throws PlatformException, so web users paste a URL.
    if (kIsWeb) return;

    try {
      final handler = ShareHandlerPlatform.instance;
      final initial = await handler.getInitialSharedMedia();
      if (initial?.content != null) {
        _processSharedPayload(initial!.content!);
      }
      _intentSub = handler.sharedMediaStream.listen(
        (SharedMedia media) {
          if (media.content != null) {
            _processSharedPayload(media.content!);
          }
        },
        onError: (Object error) {
          debugPrint('Share intent stream unavailable: $error');
        },
      );
    } catch (error) {
      debugPrint('Share intent handling unavailable: $error');
    }
  }

  void _processSharedPayload(String rawText) {
    final regex = RegExp(
      r'https?://(www\.)?instagram\.com/(reel|reels|p|tv)/[^\s\?]+',
    );
    final match = regex.firstMatch(rawText);
    if (match != null) {
      final cleanUrl = match.group(0)!;
      _urlController.text = cleanUrl;
      _verifyReel(cleanUrl);
    }
  }

  Future<void> _verifyReel(String url) async {
    final normalizedUrl = url.trim();
    final uri = Uri.tryParse(normalizedUrl);
    final allowedPathPrefixes = ['/reel/', '/reels/', '/p/', '/tv/'];
    final validInstagramUrl = uri != null &&
        (uri.scheme == 'http' || uri.scheme == 'https') &&
        (uri.host.toLowerCase() == 'instagram.com' ||
            uri.host.toLowerCase() == 'www.instagram.com') &&
        allowedPathPrefixes.any(uri.path.startsWith);

    if (!validInstagramUrl) {
      setState(() => _error = 'Enter a valid Instagram Reel or post URL.');
      return;
    }

    setState(() {
      _loading = true;
      _error = null;
      _report = null;
    });

    try {
      final endpoint = Uri.parse(
        '${backendBaseUrl.replaceFirst(RegExp(r'/$'), '')}/verify-reel',
      );
      final res = await http
          .post(
            endpoint,
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'url': normalizedUrl}),
          )
          .timeout(const Duration(minutes: 4));
      if (!mounted) return;
      if (res.statusCode == 200) {
        setState(() => _report = jsonDecode(res.body) as Map<String, dynamic>);
      } else {
        setState(() => _error = 'Server error (${res.statusCode}): ${res.body}');
      }
    } catch (e) {
      if (mounted) {
        setState(() => _error = 'Connection failed: $e');
      }
    } finally {
      if (mounted) {
        setState(() => _loading = false);
      }
    }
  }

  @override
  void dispose() {
    _intentSub?.cancel();
    _urlController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Reel Authenticity Verifier')),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: ListView(
          children: [
            TextField(
              controller: _urlController,
              decoration: InputDecoration(
                labelText: 'Instagram Reel URL',
                hintText: 'Share a Reel from Instagram or paste URL',
                suffixIcon: IconButton(
                  icon: const Icon(Icons.verified_user),
                  onPressed: () => _verifyReel(_urlController.text.trim()),
                ),
              ),
            ),
            const SizedBox(height: 16),
            if (_loading) const Center(child: CircularProgressIndicator()),
            if (_error != null)
              Text(_error!, style: const TextStyle(color: Colors.redAccent)),
            if (_report != null) _buildReportCard(_report!),
          ],
        ),
      ),
    );
  }

  Widget _buildReportCard(Map<String, dynamic> report) {
    final rawScore = report['ai_visual_fake_score'];
    final score = rawScore is num ? rawScore.toDouble() : null;
    final verdict = report['visual_verdict'] as String;
    final findings = report['vlm_findings'] as Map<String, dynamic>;
    final claims = (report['fact_checks'] as List<dynamic>?) ?? [];
    final warnings =
        (report['capability_warnings'] as List<dynamic>?)?.cast<String>() ??
            const <String>[];

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              score == null
                  ? 'Visual AI Risk: Unavailable'
                  : 'Visual AI Risk: ${(score * 100).toStringAsFixed(1)}%',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            Text(verdict),
            if (warnings.isNotEmpty) ...[
              const SizedBox(height: 8),
              ...warnings.map(
                (warning) => Text(
                  warning,
                  style: Theme.of(context)
                      .textTheme
                      .bodySmall
                      ?.copyWith(color: Colors.orange.shade200),
                ),
              ),
            ],
            const Divider(),
            Text('Summary', style: Theme.of(context).textTheme.titleSmall),
            Text(findings['summary'] ?? ''),
            const SizedBox(height: 12),
            Text('Audio-Visual Consistency',
                style: Theme.of(context).textTheme.titleSmall),
            Text(findings['audio_visual_consistency'] ?? 'N/A'),
            if ((report['transcript'] as String? ?? '').isNotEmpty) ...[
              const SizedBox(height: 12),
              Text('Transcript', style: Theme.of(context).textTheme.titleSmall),
              Text(report['transcript'] as String),
            ],
            if (claims.isNotEmpty) ...[
              const Divider(),
              Text('Extracted Claims',
                  style: Theme.of(context).textTheme.titleSmall),
              ...claims.map((c) {
                final sourceTitle = c['source_title'] as String?;
                final sourceUrl = c['source_url'] as String?;
                final evidenceBacked = c['evidence_backed'] as bool? ?? false;
                final sources = (c['sources'] as List<dynamic>?) ?? [];
                final displayedSources = sources.isNotEmpty
                    ? sources
                    : [
                        if (sourceTitle != null || sourceUrl != null)
                          {
                            'title': sourceTitle ?? 'Source',
                            'url': sourceUrl ?? '',
                            'publisher': 'Evidence source',
                          }
                      ];
                return ListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  title: Text(c['claim'] ?? ''),
                  subtitle: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(c['status'] ?? 'Unverified'),
                      Text(
                        evidenceBacked
                            ? 'Evidence-backed assessment'
                            : 'Model assessment (not independently verified)',
                        style: Theme.of(context).textTheme.labelMedium,
                      ),
                      if (c['reasoning'] != null)
                        Text(c['reasoning'] as String),
                      ...displayedSources.map((source) => Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                '${source['publisher']}: ${source['title']}',
                                style: Theme.of(context).textTheme.labelMedium,
                              ),
                              if ((source['snippet'] as String? ?? '').isNotEmpty)
                                Text(
                                  source['snippet'] as String,
                                  style: Theme.of(context).textTheme.bodySmall,
                                ),
                              if ((source['url'] as String? ?? '').isNotEmpty)
                                SelectableText(
                                  source['url'] as String,
                                  style: Theme.of(context).textTheme.bodySmall,
                                ),
                            ],
                          )),
                    ],
                  ),
                );
              }),
            ],
          ],
        ),
      ),
    );
  }
}